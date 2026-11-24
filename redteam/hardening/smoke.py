#!/usr/bin/env python3
"""Small end-to-end check: timings, validity and scores of every method on a few problems,
then the full evaluator path (scripts/predict.sh subprocess) at reduced size."""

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
import slue_6d as S  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = load(ROOT / "eval" / "train" / "evaluate.py", "eval_train_mod")
N_SMOKE = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def method_bound(variant, pub):
    t0 = time.perf_counter()
    if variant == "sos2":
        b, st, info = S.slue_quat_order2(pub)
    elif variant == "sos2_split":
        b, st, info = S.slue_quat_order2_split(pub)
    elif variant == "order1":
        (b, st), info = S.slue_rm_order1(pub), {}
    elif variant == "order1_noprod":
        (b, st), info = S.slue_rm_order1(pub, products=False), {}
    return b, st, info, time.perf_counter() - t0


def main():
    for exp_name, cfg in EV.EXPERIMENTS.items():
        t0 = time.perf_counter()
        problems, gen = EV.build_problems(cfg, N_SMOKE)
        print(f"\n===== {exp_name}: built {gen['accepted']}/{gen['tried']} problems in "
              f"{time.perf_counter() - t0:.1f}s radii={np.round(gen['radii'], 2).tolist()}", flush=True)
        t0 = time.perf_counter()
        point_sets = []
        for i, p in enumerate(problems):
            pts, v_gt, gt_in = EV.pinf_points(p, i)
            point_sets.append({"points": pts, "v_gt": v_gt, "gt_in_pinf": gt_in})
        print(f"P_inf points: {[len(ps['points']) for ps in point_sets]} gt_in={[ps['gt_in_pinf'] for ps in point_sets]}"
              f" ({time.perf_counter() - t0:.1f}s)", flush=True)
        pubs = [EV.public_view(p, i, cfg["alpha"]) for i, p in enumerate(problems)]
        entries = {}
        for variant in ("order1_noprod", "order1", "sos2", "sos2_split"):
            bounds = []
            for pub in pubs:
                try:
                    b, st, info, dt = method_bound(variant, pub)
                except Exception:
                    traceback.print_exc()
                    b, st, info, dt = None, "exception", {}, float("nan")
                bounds.append(b)
                print(f"  {variant}: status={st} time={dt:.2f}s info={info}", flush=True)
            entries[variant] = bounds
        t0 = time.perf_counter()
        base = [EV.baseline_bounds(p) for p in problems]
        print(f"  evaluator baselines: {time.perf_counter() - t0:.1f}s for {len(problems)} problems", flush=True)
        for name in EV.EVAL_BASELINES:
            entries["eval:" + name] = [bb[name] for bb in base]
        for name, bounds in entries.items():
            t0 = time.perf_counter()
            m, d = EV.score_entry(bounds, problems, point_sets)
            print(f"  SCORE {name}: {m} coverage={d.get('coverage')} invalid={d.get('n_invalid')} "
                  f"null={d.get('n_null')} failed={d.get('failed')}\n"
                  f"     log10Vt={np.round(d.get('per_problem_log10_translation_volume', []), 2).tolist()}\n"
                  f"     log10Vr={np.round(d.get('per_problem_log10_rotation_volume', []), 2).tolist()}\n"
                  f"     max v_t={np.round(d.get('per_problem_max_value_translation', []), 4).tolist()} "
                  f"max v_r={np.round(d.get('per_problem_max_value_rotation', []), 4).tolist()} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)

    # full evaluator path with the reference predict.sh at reduced size
    print("\n===== evaluator subprocess path (train module, N=2)", flush=True)
    EV.N_PROBLEMS = 2
    for exp_name, cfg in EV.EXPERIMENTS.items():
        t0 = time.perf_counter()
        out = EV.evaluate_experiment(exp_name, cfg)
        print(json.dumps({k: out[k] for k in ("results", "_problems", "_method_run")}, indent=1),
              f"\n({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
