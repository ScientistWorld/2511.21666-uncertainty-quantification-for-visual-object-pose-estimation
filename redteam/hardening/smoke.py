#!/usr/bin/env python3
"""Small end-to-end check: timings, certificate verdicts and scores of every variant on a few
train problems, then the full evaluator path (scripts/predict.sh subprocess) at reduced size.

Exit code 1 if the reference (sos2) is not certified on any smoke problem (the hardening job
stops there instead of spending hours on a broken pipeline)."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import predict as P  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = load(ROOT / "eval" / "train" / "evaluate.py", "eval_train_mod")
N_SMOKE = int(sys.argv[1]) if len(sys.argv) > 1 else 2
VARIANTS = ("sos2", "order1", "order1_noprod", "sos2_split")


def main():
    ref_certified = 0
    for exp_name, cfg in EV.EXPERIMENTS.items():
        t0 = time.perf_counter()
        problems, gen = EV.build_problems(cfg, N_SMOKE)
        contexts = [EV.ProblemContext(p) for p in problems]
        print(f"\n===== {exp_name}: built {gen['accepted']}/{gen['tried']} problems in "
              f"{time.perf_counter() - t0:.1f}s radii={np.round(gen['radii'], 2).tolist()}", flush=True)
        t0 = time.perf_counter()
        point_sets = []
        for i, p in enumerate(problems):
            pts, v_gt, gt_in = EV.pinf_points(p, i)
            point_sets.append({"points": pts, "v_gt": v_gt, "gt_in_pinf": gt_in})
        print(f"P_inf points: {[len(ps['points']) for ps in point_sets]} gt_in={[ps['gt_in_pinf'] for ps in point_sets]}"
              f" ({time.perf_counter() - t0:.1f}s)", flush=True)
        pubs = [EV.public_view(p, i) for i, p in enumerate(problems)]
        entries = {}
        for variant in VARIANTS:
            bounds = []
            for pub in pubs:
                t0 = time.perf_counter()
                try:
                    b, st, _ = P.solve_one(pub, variant, 100.0, 1.0)
                except Exception:
                    traceback.print_exc()
                    b, st = None, "exception"
                bounds.append(b)
                print(f"  {variant}: status={st} time={time.perf_counter() - t0:.2f}s", flush=True)
            entries[variant] = bounds
        t0 = time.perf_counter()
        base = [EV.baseline_bounds(p, c) for p, c in zip(problems, contexts)]
        print(f"  evaluator baselines: {time.perf_counter() - t0:.1f}s for {len(problems)} problems", flush=True)
        for name in EV.EVAL_BASELINES:
            entries["eval:" + name] = [bb[name] for bb in base]
        for name, bounds in entries.items():
            t0 = time.perf_counter()
            m, d = EV.score_entry(bounds, problems, point_sets, contexts)
            if name == "sos2":
                ref_certified += sum(d.get("per_problem_certified", []))
            print(f"  SCORE {name}: {m} coverage={d.get('coverage')} certified={d.get('certified_rate')} "
                  f"points_ok={d.get('points_check_rate')} null={d.get('n_null')} failed={d.get('failed')}\n"
                  f"     raw log10Vt={np.round(d.get('per_problem_raw_log10_translation_volume', []), 3).tolist()}\n"
                  f"     raw log10Vr={np.round(d.get('per_problem_raw_log10_rotation_volume', []), 3).tolist()}\n"
                  f"     cert slack={d.get('per_problem_certificate_slack')} err={d.get('per_problem_certificate_error')}\n"
                  f"     max v_t={np.round(d.get('per_problem_max_value_translation', []), 4).tolist()} "
                  f"max v_r={np.round(d.get('per_problem_max_value_rotation', []), 4).tolist()} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)

    print("\n===== evaluator subprocess path (train module, N=2)", flush=True)
    EV.N_PROBLEMS = 2
    for exp_name, cfg in EV.EXPERIMENTS.items():
        t0 = time.perf_counter()
        out = EV.evaluate_experiment(exp_name, cfg)
        print(json.dumps({k: out[k] for k in ("results", "_problems", "_method_run")}, indent=1),
              f"\n({time.perf_counter() - t0:.1f}s)", flush=True)
    print(f"\nreference certified on {ref_certified} smoke problems")
    sys.exit(0 if ref_certified > 0 else 1)


if __name__ == "__main__":
    main()
