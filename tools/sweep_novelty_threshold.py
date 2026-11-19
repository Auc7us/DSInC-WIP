import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))
from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager
from vlfm.utils.feature_fusion import FusionWindow, compute_cosine_similarity


def load_streams(root: Path, episode: str = None):
    streams, meta = {}, {}
    for path in sorted(root.rglob("view_*_prompt_*_step_*.pt")):
        blob = torch.load(path, map_location="cpu")
        if episode is not None and str(blob["episode"]) != str(episode):
            continue
        robot = int(blob["robot"])
        key = (int(blob["view"]), int(blob["prompt"]))
        streams.setdefault(robot, {}).setdefault(key, []).append(
            (int(blob["end_step"]), blob["embeddings"])
        )
        meta.setdefault(robot, set()).add((blob["schedule"], blob["fusion_mode"], str(blob["episode"])))
    ordered = {}
    for robot, per_key in streams.items():
        ordered[robot] = {}
        for key, chunks in per_key.items():
            chunks.sort(key=lambda item: item[0])
            frames = []
            for _end_step, block in chunks:
                frames.extend(block[i] for i in range(block.shape[0]))
            ordered[robot][key] = frames
    return ordered, meta


def sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def peer_max(feat, peers):
    if not peers:
        return 0.0
    best = -1.0
    for peer in peers:
        score = compute_cosine_similarity(feat, peer)
        if score > best:
            best = score
    return best


def replay(streams, *, tau, novelty_beta, mu, beta_g, window, patience,
           sharing_start_step, fifo_size, fusion_mode="cosine"):
    manager = FusedFeatureExchangeManager()
    for robot in sorted(streams):
        manager.register_agent(robot)
    windows = {robot: {} for robot in streams}
    peer_index = {robot: [] for robot in streams}
    scores, novelties, accumulator_norms = [], [], []
    sent = blocked_redundant = blocked_echo = 0

    total_steps = max(len(f) for per_key in streams.values() for f in per_key.values())
    for step in range(total_steps):
        for robot in sorted(streams):
            sharing = step >= sharing_start_step
            active = {k: f[step] for k, f in streams[robot].items() if step < len(f)}
            if not active:
                continue

            for key, feat in active.items():
                win = windows[robot].get(key)
                if win is None:
                    win = FusionWindow(
                        window, patience, tau, fusion_mode,
                        mu if fusion_mode in ("cosine", "convex") else None,
                        beta_g if fusion_mode in ("cosine", "convex") else None,
                    )
                    windows[robot][key] = win
                win.accumulate(feat)
                if win.fused is not None:
                    accumulator_norms.append(float(win.fused.norm(dim=-1).mean()))

            if sharing:
                peer_index[robot].extend(manager.retrieve(robot))
                if len(peer_index[robot]) > fifo_size:
                    peer_index[robot] = peer_index[robot][-fifo_size:]

            similarity = {}
            for key, feat in active.items():
                score = peer_max(feat, peer_index[robot])
                similarity[key] = score
                scores.append(score)
                activation = sigmoid((score - tau) / novelty_beta)
                novelties.append(min(max(1.0 - score * activation, 0.0), 1.0))

            for key in active:
                win = windows[robot][key]
                was_redundant = bool(peer_index[robot]) and similarity[key] >= tau
                closing = win.count >= win.size
                outgoing = win.finish_step(similarity[key], bool(peer_index[robot]), sharing)
                if outgoing is None:
                    if closing and sharing and was_redundant:
                        blocked_redundant += 1
                    continue
                echo = max(
                    (compute_cosine_similarity(outgoing, peer) for peer in peer_index[robot]),
                    default=-1.0,
                )
                if echo >= tau:
                    blocked_echo += 1
                else:
                    manager.push(robot, outgoing)
                    sent += 1

    return {
        "scores": scores,
        "novelties": novelties,
        "accumulator_norms": accumulator_norms,
        "packets_sent": sent,
        "packets_blocked_redundant": blocked_redundant,
        "packets_blocked_echo": blocked_echo,
    }


def quantiles(values):
    if not values:
        return {}
    x = torch.tensor(values, dtype=torch.float64)
    q = torch.quantile(x, torch.tensor([0., .05, .25, .5, .75, .95, 1.], dtype=torch.float64))
    return dict(zip(("min", "q05", "q25", "median", "q75", "q95", "max"), [round(v, 6) for v in q.tolist()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, required=True,
                        help="directory of logged windows (--comm_embedding_log_dir output)")
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    parser.add_argument("--episode", default=None, help="restrict to one logged episode id")
    parser.add_argument("--tau", type=float, nargs="+",
                        default=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
                        help="novelty thresholds to sweep")
    parser.add_argument("--comm_novelty_beta", type=float, default=0.003)
    parser.add_argument("--comm_fusion_mu", type=float, required=True)
    parser.add_argument("--comm_fusion_beta", type=float, required=True)
    parser.add_argument("--comm_fuse_window", type=int, default=8)
    parser.add_argument("--comm_redundancy_patience", type=int, default=5)
    parser.add_argument("--sharing_start_step", type=int, default=0,
                        help="observation step at which exchange becomes eligible")
    parser.add_argument("--comm_feature_fifo_size", type=int, default=500)
    parser.add_argument("--comm_fusion_mode", choices=["legacy", "cosine", "convex"], default="cosine",
                        help="fusion used to rebuild outgoing packets; legacy vs cosine changes "
                             "the pre-normalization distribution of m_t^i and hence the cosines")
    args = parser.parse_args()

    streams, meta = load_streams(args.embeddings, args.episode)
    if len(streams) < 2:
        parser.error(f"need logged windows from two robots, found {sorted(streams)}")
    for robot in sorted(streams):
        lengths = {k: len(v) for k, v in streams[robot].items()}
        print(f"robot {robot}: streams={len(lengths)} observations={sorted(set(lengths.values()))} "
              f"meta={sorted(meta[robot])}")

    report = {"config": vars(args) | {"embeddings": str(args.embeddings), "output": str(args.output)},
              "sweep": []}
    header = (f"{'tau':>6}{'redundant%':>12}{'novelty_med':>13}{'novelty_q05':>13}"
              f"{'sent':>7}{'blk_redun':>11}{'blk_echo':>10}")
    print("\n" + header)
    print("-" * len(header))
    for tau in args.tau:
        out = replay(
            streams, tau=tau, novelty_beta=args.comm_novelty_beta,
            mu=args.comm_fusion_mu, beta_g=args.comm_fusion_beta,
            window=args.comm_fuse_window, patience=args.comm_redundancy_patience,
            sharing_start_step=args.sharing_start_step, fifo_size=args.comm_feature_fifo_size,
            fusion_mode=args.comm_fusion_mode,
        )
        scores, novelties = out["scores"], out["novelties"]
        scored = [s for s in scores if s != 0.0]
        redundant = sum(1 for s in scored if s >= tau)
        frac = 100.0 * redundant / len(scored) if scored else float("nan")
        nq = quantiles(novelties)
        row = {
            "tau": tau,
            "observations_scored_against_peers": len(scored),
            "redundant_fraction_pct": round(frac, 3),
            "novelty": nq,
            "peer_cosine": quantiles(scored),
            "packets_sent": out["packets_sent"],
            "packets_blocked_redundant": out["packets_blocked_redundant"],
            "packets_blocked_echo": out["packets_blocked_echo"],
        }
        report["sweep"].append(row)
        print(f"{tau:>6.2f}{frac:>12.1f}{nq.get('median', float('nan')):>13.4f}"
              f"{nq.get('q05', float('nan')):>13.4f}{out['packets_sent']:>7}"
              f"{out['packets_blocked_redundant']:>11}{out['packets_blocked_echo']:>10}")

    baseline = report["sweep"][0]
    report["accumulator_norm_pre_normalization"] = quantiles(
        replay(streams, tau=args.tau[0], novelty_beta=args.comm_novelty_beta,
               mu=args.comm_fusion_mu, beta_g=args.comm_fusion_beta,
               window=args.comm_fuse_window, patience=args.comm_redundancy_patience,
               sharing_start_step=args.sharing_start_step,
               fifo_size=args.comm_feature_fifo_size,
               fusion_mode=args.comm_fusion_mode)["accumulator_norms"]
    )
    print("\npeer cosine distribution (tau-independent scoring input, at tau="
          f"{args.tau[0]}): {baseline['peer_cosine']}")
    print("accumulator ||m_t^i|| before Eq. (2) normalization: "
          f"{report['accumulator_norm_pre_normalization']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
