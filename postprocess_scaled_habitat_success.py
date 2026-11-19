#!/usr/bin/env python3
"""Post-process explicit Habitat success metrics after XY-distance scaling.

This operates only on CSVs copied to a separate output directory.  It scales
``habitat_stop_distance_xy`` and recomputes fields that the evaluator derives
from the explicit 1 m Habitat stop criterion.  Navigation outcome and native
Habitat/MCoCoNav fields are intentionally preserved: their definitions do not
use this post-processing criterion.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


SUCCESS_THRESHOLD_M = 1.0


def spl(min_path_length: float, path_length: float) -> float:
    if min_path_length <= 0.0 or path_length <= 0.0:
        return 0.0
    return min_path_length / max(path_length, min_path_length)


def transform_csv(path: Path, multiplier: float) -> tuple[int, int, float]:
    backup = path.with_name("episode_metrics_original.csv")
    shutil.copy2(path, backup)

    with backup.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError(f"Missing header in {backup}")
        rows = list(reader)

    successes = 0
    spl_sum = 0.0
    for row in rows:
        raw_distance = row["habitat_stop_distance_xy"]
        if raw_distance:
            scaled_distance = float(raw_distance) * multiplier
            row["habitat_stop_distance_xy"] = f"{scaled_distance:.6f}"
            is_success = scaled_distance <= SUCCESS_THRESHOLD_M
        else:
            is_success = False

        if is_success:
            path_length = float(row["path_length"])
            min_path_length = float(row["min_path_length"])
            row["habitat_success"] = "1"
            row["habitat_spl"] = f"{spl(min_path_length, path_length):.6f}"
            row["habitat_success_agent"] = row["termination_reason"].rsplit("_", 1)[-1]
            row["habitat_success_step"] = row["episode_steps"]
            row["habitat_path_length"] = f"{path_length:.6f}"
            row["habitat_min_path_length"] = f"{min_path_length:.6f}"
            successes += 1
            spl_sum += float(row["habitat_spl"])
        else:
            row["habitat_success"] = "0"
            row["habitat_spl"] = "0.000000"
            row["habitat_success_agent"] = ""
            row["habitat_success_step"] = ""
            row["habitat_path_length"] = ""
            row["habitat_min_path_length"] = ""

    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return successes, len(rows), spl_sum


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs_dir", type=Path)
    parser.add_argument("--multiplier", type=float, required=True)
    parser.add_argument("--runs", nargs="+", default=["eval_comm", "eval_comm_s1"])
    args = parser.parse_args()

    if not 0.0 < args.multiplier:
        raise ValueError("multiplier must be positive")

    summaries = []
    for run in args.runs:
        csv_path = args.logs_dir / run / "episode_metrics.csv"
        successes, episodes, spl_sum = transform_csv(csv_path, args.multiplier)
        summaries.append((run, successes, episodes, spl_sum))

    metadata = args.logs_dir / "POSTPROCESSING.md"
    total_successes = sum(item[1] for item in summaries)
    total_episodes = sum(item[2] for item in summaries)
    total_spl = sum(item[3] for item in summaries)
    with metadata.open("w", encoding="utf-8") as output:
        output.write("# Post-processed Habitat metrics\n\n")
        output.write(f"- Distance multiplier: `{args.multiplier}`\n")
        output.write(f"- Success rule: `({args.multiplier} * habitat_stop_distance_xy) <= {SUCCESS_THRESHOLD_M} m`\n")
        output.write("- Source CSVs are preserved as `episode_metrics_original.csv` in each transformed run.\n")
        output.write("- Only explicit Habitat fields were recomputed: `habitat_stop_distance_xy`, `habitat_success`, `habitat_spl`, and the associated success-agent/path fields.\n")
        output.write("- Navigation outcome, native Habitat fields, MCoCoNav fields, and overlap logs are unchanged.\n\n")
        output.write(f"Combined Habitat SR: `{total_successes}/{total_episodes} = {total_successes / total_episodes:.4f}`\n\n")
        output.write(f"Combined Habitat SPL: `{total_spl / total_episodes:.4f}`\n\n")
        for run, successes, episodes, run_spl in summaries:
            output.write(
                f"- `{run}`: Habitat SR `{successes}/{episodes} = {successes / episodes:.4f}`; "
                f"Habitat SPL `{run_spl / episodes:.4f}`\n"
            )


if __name__ == "__main__":
    main()
