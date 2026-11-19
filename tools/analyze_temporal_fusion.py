import argparse
import json
import math
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))
from vlfm.utils.feature_fusion import per_query_gated_fusion


def replay(frames, mode, mu=None, beta=None, ema_history=2 / 3):
    base = frames[0] if mode == "legacy" else F.normalize(frames[0], dim=-1)
    norms = [base.norm(dim=-1)]
    cosines, gates = [], []
    for index, frame in enumerate(frames[1:], start=1):
        unit = F.normalize(frame, dim=-1)
        cosine = (F.normalize(base, dim=-1) * unit).sum(-1).clamp(-1, 1)
        cosines.append(cosine)
        if mode in ("legacy", "cosine"):
            gate = (torch.sigmoid((base * frame).sum(-1) / math.sqrt(frame.shape[-1]))
                    if mode == "legacy" else torch.sigmoid((cosine - mu) / beta))
            gates.append(gate)
            base = per_query_gated_fusion(base, frame, mode=mode, mu=mu, beta_g=beta)
        elif mode in ("ema", "normalized_ema"):
            base = ema_history * base + (1 - ema_history) * unit
            if mode == "normalized_ema":
                base = F.normalize(base, dim=-1)
        elif mode == "mean":
            base = (index * base + unit) / (index + 1)
        else:
            raise ValueError(mode)
        norms.append(base.norm(dim=-1))
    return base, torch.cat(cosines), torch.cat(gates) if gates else torch.empty(0), torch.stack(norms)


def stats(values):
    x = torch.as_tensor(values).float().flatten()
    return dict(zip(("min", "q05", "q25", "median", "q75", "q95", "max"),
                    torch.quantile(x, torch.tensor([0., .05, .25, .5, .75, .95, 1.])).tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=64)
    parser.add_argument("--max-windows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if args.permutations < 1 or args.max_windows < 1:
        parser.error("permutations and max-windows must be positive")
    torch.set_num_threads(1)
    rng = random.Random(args.seed)
    paths = sorted(args.embeddings.rglob("*.pt"))
    if not paths:
        parser.error("No logged .pt windows found")
    if len(paths) > args.max_windows:
        paths = sorted(rng.sample(paths, args.max_windows))
    records = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        frames = payload["embeddings"].float()
        if frames.ndim != 3 or len(frames) < 2 or not torch.isfinite(frames).all():
            parser.error(f"Expected finite (H>=2,K,D) embeddings: {path}")
        if records and frames.shape != records[0][1].shape:
            parser.error("Analyze one window size and token shape at a time")
        session = path.relative_to(args.embeddings).parts[0].split("_")[0]
        records.append((path, frames, (session, str(payload["episode"]))))
    groups = sorted(set(r[2] for r in records))
    rng.shuffle(groups)
    held_out = set(groups[max(1, int(len(groups) * .8)):])
    train = [r for r in records if r[2] not in held_out]
    evaluation = [r for r in records if r[2] in held_out] if held_out else train
    history = []
    mode, mu, beta = "legacy", None, None
    for iteration in range(4):
        scores = torch.cat([replay(r[1], mode, mu, beta)[1] for r in train])
        q25, med, q75 = torch.quantile(scores, torch.tensor([.25, .5, .75])).tolist()
        mu, beta = med, max((q75 - q25) / 2, 1e-4)
        history.append({"iteration": iteration, "mu": mu, "beta_g": beta, "cosines": stats(scores)})
        mode = "cosine"
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = {
        "comm_schedule": "fixed", "comm_fusion_mode": "cosine",
        "comm_fusion_mu": mu, "comm_fusion_beta": beta,
        "status": "held_out_episodes" if held_out else "diagnostic_only_no_held_out_episodes",
        "calibration_windows": len(train), "evaluation_windows": len(evaluation),
        "episodes": len(groups), "refits": history,
        "note": "Gate calibration only; tau and navigation performance still require validation.",
    }
    modes = ("legacy", "cosine", "ema", "normalized_ema", "mean")
    results = {m: {"angles": [], "window_medians": [], "cosines": [], "gates": [], "norms": []} for m in modes}
    generator = torch.Generator().manual_seed(args.seed)
    for _, frames, _ in evaluation:
        permutations = [torch.randperm(len(frames), generator=generator) for _ in range(args.permutations)]
        for method in modes:
            original, cosines, gates, norms = replay(frames, method, mu, beta)
            data = results[method]
            data["cosines"].append(cosines)
            data["gates"].append(gates)
            data["norms"].append(norms.mean(-1))
            for order in permutations:
                permuted = replay(frames[order], method, mu, beta)[0]
                similarity = F.cosine_similarity(original.flatten().double(), permuted.flatten().double(), dim=0).clamp(-1, 1)
                data["angles"].append(math.degrees(math.acos(similarity.item())))
            data["window_medians"].append(torch.tensor(data["angles"][-args.permutations:]).median().item())
    summary = {"calibration": calibration, "seed": args.seed, "permutations_per_window": args.permutations,
               "input_files": [str(r[0]) for r in records], "methods": {}}
    summary["paired_windows"] = [
        {"file": str(record[0]), "legacy_median_degrees": old, "cosine_median_degrees": new,
         "cosine_improves": new < old}
        for record, old, new in zip(evaluation, results["legacy"]["window_medians"], results["cosine"]["window_medians"])
    ]
    for method, data in results.items():
        gates = torch.cat(data["gates"])
        summary["methods"][method] = {
            "permutation_angle_degrees": stats(data["angles"]),
            "gate_input_cosines": stats(torch.cat(data["cosines"])),
            "gates": stats(gates) if gates.numel() else None,
            "fraction_gates_below_005": (gates < .05).float().mean().item() if gates.numel() else None,
            "fraction_gates_above_095": (gates > .95).float().mean().item() if gates.numel() else None,
            "mean_token_norm_by_step": torch.stack(data["norms"]).mean(0).tolist(),
        }
    (args.output / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    (args.output / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method, data in results.items():
        axes[0].hist(data["angles"], bins=30, histtype="step", label=method)
        axes[1].plot(range(1, len(data["norms"][0]) + 1), torch.stack(data["norms"]).mean(0), label=method)
    for method in ("legacy", "cosine"):
        axes[2].hist(torch.cat(results[method]["gates"]).numpy(), bins=30, histtype="step", label=method)
    for ax in axes:
        ax.legend(fontsize=8)
    axes[0].set(xlabel="Angle from chronological fusion (degrees)", ylabel="Count")
    axes[1].set(xlabel="Observation in window", ylabel="Mean token norm")
    axes[2].set(xlabel="Gate g", ylabel="Count")
    fig.suptitle(f"Temporal fusion diagnostics — {len(evaluation)} windows; {calibration['status']}")
    fig.tight_layout()
    fig.savefig(args.output / "fusion_diagnostics.png", dpi=180)
    print(json.dumps({"calibration": calibration, "methods": summary["methods"]}, indent=2))


if __name__ == "__main__":
    main()
