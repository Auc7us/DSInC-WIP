#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def parse_bool_like(value: str) -> float:
    v = (value or "").strip().lower()
    if v in {"1", "true", "yes", "y", "success"}:
        return 1.0
    if v in {"0", "false", "no", "n", "failure"}:
        return 0.0
    return 0.0


def parse_float(value: str):
    if value is None:
        return None
    v = value.strip()
    if not v or v.upper() == "NA":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute SR_obj, SR, and corrected SPL from episode_metrics.csv"
    )
    parser.add_argument("csv_path", type=Path, help="Path to episode_metrics.csv")
    parser.add_argument(
        "--show-mismatches",
        type=int,
        default=10,
        help="How many SPL mismatch rows to print (default: 10)",
    )
    args = parser.parse_args()

    total = 0
    sum_success_metric = 0.0
    sum_object_found = 0.0
    sum_spl_recomputed = 0.0
    sum_spl_logged = 0.0
    have_logged_spl = 0
    mismatches = []

    with args.csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "success_metric",
            "object_found",
            "path_length",
            "min_path_length",
            "spl_metric",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        for row in reader:
            total += 1
            success = parse_float(row["success_metric"]) or 0.0
            object_found = parse_bool_like(row["object_found"])
            path_length = parse_float(row["path_length"])
            min_path_length = parse_float(row["min_path_length"])
            spl_logged = parse_float(row["spl_metric"])

            sum_success_metric += success
            sum_object_found += object_found

            if (
                path_length is not None
                and min_path_length is not None
                and path_length > 0
                and min_path_length >= 0
            ):
                spl_recomputed = success * min(1.0, min_path_length / path_length)
            else:
                spl_recomputed = 0.0

            sum_spl_recomputed += spl_recomputed

            if spl_logged is not None:
                have_logged_spl += 1
                sum_spl_logged += spl_logged
                if abs(spl_logged - spl_recomputed) > 1e-6:
                    mismatches.append(
                        (
                            row.get("episode_index", str(total)),
                            success,
                            path_length,
                            min_path_length,
                            spl_logged,
                            spl_recomputed,
                        )
                    )

    if total == 0:
        raise ValueError("CSV has no data rows.")

    sr_obj = sum_object_found / total
    sr = sum_success_metric / total
    avg_spl = sum_spl_recomputed / total
    avg_logged_spl = (sum_spl_logged / have_logged_spl) if have_logged_spl else float("nan")

    print(f"Rows: {total}")
    print(f"SR_obj (object_found rate): {sr_obj:.6f}")
    print(f"SR (avg success_metric):    {sr:.6f}")
    print(f"avg SPL (recomputed):       {avg_spl:.6f}")
    if have_logged_spl:
        print(f"avg SPL (logged spl_metric):{avg_logged_spl:.6f}")
        print(f"SPL mismatch rows:          {len(mismatches)}")

    if mismatches and args.show_mismatches > 0:
        print("\nExample mismatches (episode_index, success, path, min_path, spl_logged, spl_recomputed):")
        for m in mismatches[: args.show_mismatches]:
            print(
                f"{m[0]}, {m[1]:.1f}, {m[2]:.6f}, {m[3]:.6f}, {m[4]:.6f}, {m[5]:.6f}"
            )


if __name__ == "__main__":
    main()
