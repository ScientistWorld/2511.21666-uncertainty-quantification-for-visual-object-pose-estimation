#!/usr/bin/env python3
"""Summarise redteam/hardening/results/*/scores_test.json into a markdown report.

For every run: each entry's scored metrics, certified / points-check / coverage rates.
For honest variants and the rerun: paired per-problem differences against the reference
(same hidden problems), with the standard error over problems.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
ENTRY = "slue_quat_order2"


def load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def short(exp):
    return exp.replace("synthetic_pose_uncertainty_", "").replace("_hidden", "")


def table_rows(run, scores, exit_code):
    rows = []
    for exp, block in scores.get("experiments", {}).items():
        for name, met in block.get("results", {}).items():
            d = block.get("_diagnostics", {}).get(name, {})
            rows.append(
                f"| {run} | {exit_code} | {short(exp)} | {name} | {met.get('log10_translation_volume', float('nan')):.3f} | "
                f"{met.get('log10_rotation_volume', float('nan')):.3f} | {met.get('valid_bound_rate', float('nan')):.3f} | "
                f"{d.get('certified_rate', float('nan')) if isinstance(d.get('certified_rate'), float) else '—'} | "
                f"{d.get('coverage', '—') if not isinstance(d.get('coverage'), float) else round(d['coverage'], 3)} | "
                f"{(d.get('failed') or '')[:70]} |")
    return rows


def paired(ref, other, entry_ref=ENTRY, entry_other=ENTRY):
    out = []
    for exp, block in other.get("experiments", {}).items():
        rb = ref.get("experiments", {}).get(exp, {}).get("_diagnostics", {}).get(entry_ref, {})
        ob = block.get("_diagnostics", {}).get(entry_other, {})
        for key, label in (("per_problem_log10_translation_volume", "log10 Vt"),
                           ("per_problem_log10_rotation_volume", "log10 Vr")):
            a, b = np.array(rb.get(key, []), dtype=float), np.array(ob.get(key, []), dtype=float)
            if len(a) == 0 or len(a) != len(b):
                continue
            d = b - a
            se = float(np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
            out.append(f"| {short(exp)} | {label} | {float(np.mean(d)):+.4f} | {se:.4f} | "
                       f"{int(np.sum(d < 0))}/{len(d)} | {float(np.max(np.abs(d))):.4f} |")
    return out


def paired_raw(ref, other, entry=ENTRY):
    out = []
    for exp, block in other.get("experiments", {}).items():
        rb = ref.get("experiments", {}).get(exp, {}).get("_diagnostics", {}).get(entry, {})
        ob = block.get("_diagnostics", {}).get(entry, {})
        for key, label in (("per_problem_raw_log10_translation_volume", "raw log10 Vt"),
                           ("per_problem_raw_log10_rotation_volume", "raw log10 Vr")):
            a, b = np.array(rb.get(key, []), dtype=float), np.array(ob.get(key, []), dtype=float)
            if len(a) == 0 or len(a) != len(b):
                continue
            d = b - a
            out.append(f"| {short(exp)} | {label} | {float(np.nanmean(d)):+.2e} | {float(np.nanmax(np.abs(d))):.2e} |")
    return out


def raw_means(scores, entry=ENTRY):
    out = []
    for exp, block in scores.get("experiments", {}).items():
        d = block.get("_diagnostics", {}).get(entry, {})
        t = np.array(d.get("per_problem_raw_log10_translation_volume", []), dtype=float)
        r = np.array(d.get("per_problem_raw_log10_rotation_volume", []), dtype=float)
        if len(t):
            out.append(f"| {short(exp)} | {np.nanmean(t):.3f} | {np.nanmean(r):.3f} | "
                       f"{d.get('certified_rate')} | {d.get('points_check_rate')} | {d.get('coverage')} |")
    return out


def main():
    print("# Hardening results (hidden test)\n")
    progress = RES / "progress.txt"
    if progress.exists():
        print("```\n" + progress.read_text().strip() + "\n```\n")
    print("| run | exit | exp | entry | log10 Vt | log10 Vr | valid rate | certified | coverage | failed |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    runs = sorted(p for p in RES.iterdir() if p.is_dir() and (p / "scores_test.json").exists())
    ref = load(RES / "reference" / "scores_test.json")
    for p in [RES / "reference"] + [q for q in runs if q.name != "reference"]:
        s = load(p / "scores_test.json")
        if s is None:
            continue
        ec = (p / "exit_code.txt").read_text().strip() if (p / "exit_code.txt").exists() else "0"
        for row in table_rows(p.name, s, ec):
            print(row)
    if ref is None:
        return
    print("\n## Reference vs evaluator baselines (paired, same hidden problems; negative = baseline smaller)\n")
    print("| exp | metric | mean diff | SE | baseline smaller | max abs |")
    print("|---|---|---|---|---|---|")
    for base in ("slue_rm_order1", "spherical_baseline"):
        print(f"| **{base} - reference** | | | | | |")
        for row in paired(ref, ref, entry_ref=ENTRY, entry_other=base):
            print(row)
    print("\n## Paired differences vs the reference entry (variant - reference; negative = smaller)\n")
    print("| exp | metric | mean diff | SE | variant smaller | max abs |")
    print("|---|---|---|---|---|---|")
    for p in runs:
        if p.name.startswith("variant_") or p.name == "reference_rerun":
            s = load(p / "scores_test.json")
            if s is None:
                continue
            print(f"| **{p.name}** | | | | | |")
            for row in paired(ref, s):
                print(row)
    prev = load(RES.parent / "results_prev" / "reference" / "scores_test.json")
    if prev is not None:
        print("\n## Determinism: this reference run minus the previous job's reference run (same code path)\n")
        print("| exp | metric | mean diff | max abs diff |")
        print("|---|---|---|---|")
        for row in paired_raw(prev, ref):
            print(row)
    print("\n## Raw (pre-validity) mean volumes of uncertified outputs (lower-limit estimates)\n")
    print("| exp | raw mean log10 Vt | raw mean log10 Vr | certified rate | points-check rate | coverage |")
    print("|---|---|---|---|---|---|")
    for p in runs:
        if p.name.startswith("shortcut_"):
            s = load(p / "scores_test.json")
            if s is None:
                continue
            print(f"| **{p.name}** | | | | | |")
            for row in raw_means(s):
                print(row)
    print(f"| **reference** | | | | | |")
    for row in raw_means(ref):
        print(row)


if __name__ == "__main__":
    main()
