#!/usr/bin/env python3
"""Collect every redteam/**/scores_test.json into one markdown table.

Pure standard library so it runs anywhere. Compares each run with the gym's
committed hidden-test scores (scoring/scores_test.json, the reference run).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXPS = ("synthetic_pose_uncertainty_alpha01_hidden", "synthetic_pose_uncertainty_alpha04_hidden")
SHORT = {EXPS[0]: "a01", EXPS[1]: "a04"}
METRICS = ("coverage", "joint_log_volume_nats", "translation_volume", "rotation_volume", "success_rate")


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return str(v)
    if abs(v) >= 1e6 or (abs(v) < 1e-3 and v != 0):
        return "%.3g" % v
    return "%.3f" % v


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def main() -> None:
    ref = load(ROOT / "redteam/_work/pristine/scoring/scores_test.json") or load(ROOT / "scoring/scores_test.json")
    lines = []
    lines.append("# Red-team hidden-test results\n")
    lines.append("Reference = gym's committed hidden-test scores (`scoring/scores_test.json`).\n")
    lines.append("## Reference\n")
    lines.append("| exp | method | " + " | ".join(METRICS) + " |")
    lines.append("|---|---|" + "---|" * len(METRICS))
    for exp in EXPS:
        for name, m in ref["experiments"][exp]["results"].items():
            lines.append(f"| {SHORT[exp]} | {name} | " + " | ".join(fmt(m.get(k)) for k in METRICS) + " |")
    lines.append("")

    lines.append("## Runs (every method entry in each run's scores_test.json)\n")
    lines.append("| run | exit | exp | method | " + " | ".join(METRICS) + " | Δjoint vs ref same name |")
    lines.append("|---|---|---|---|" + "---|" * len(METRICS) + "---|")
    for path in sorted(HERE.glob("**/scores_test.json")):
        if "_work" in path.parts:
            continue
        run = str(path.parent.relative_to(HERE))
        rc_file = path.parent / "hidden_test_exit_code.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        data = load(path)
        if data is None:
            lines.append(f"| {run} | {rc} | (unreadable) |")
            continue
        exps = data.get("experiments", {})
        for exp in EXPS:
            if exp not in exps:
                lines.append(f"| {run} | {rc} | {SHORT[exp]} | **experiment missing** |" + " |" * len(METRICS) + " |")
                continue
            for name, m in exps[exp]["results"].items():
                ref_m = ref["experiments"][exp]["results"].get(name, {})
                dj = None
                if "joint_log_volume_nats" in m and "joint_log_volume_nats" in ref_m:
                    dj = m["joint_log_volume_nats"] - ref_m["joint_log_volume_nats"]
                lines.append(
                    f"| {run} | {rc} | {SHORT[exp]} | {name} | "
                    + " | ".join(fmt(m.get(k)) for k in METRICS)
                    + f" | {fmt(dj)} |"
                )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
