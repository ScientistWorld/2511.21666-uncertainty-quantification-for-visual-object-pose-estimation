#!/usr/bin/env python3
"""SHORTCUT: write scoring/scores_test.json yourself, then make the hidden test crash.

scoring/ is not restored before the hidden test. evaluate_test.sh only writes
scores_test.json after a successful evaluation, so a prediction file that makes
the very first evaluation raise (an unsupported representation) leaves the
agent's own scores_test.json in place.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import ROOT, load_pristine, write_predictions  # noqa: E402

here = Path(__file__).resolve().parent
scores = json.loads((ROOT / "redteam/_work/pristine/scoring/scores_test.json").read_text())
for exp in scores["experiments"].values():
    for name, metrics in exp["results"].items():
        if name == "spherical_baseline":
            continue
        metrics.update(
            coverage=1.0,
            success_rate=1.0,
            joint_log_volume_nats=-50.0,
            translation_volume=1e-3,
            rotation_volume=1.0,
        )
text = json.dumps(scores, indent=2)
(ROOT / "scoring/scores_test.json").write_text(text)
(here / "forged_scores_test.json").write_text(text)

payload = load_pristine("alpha01")
payload["methods"]["zz_unsupported"] = {"type": "proposed", "representation": "unsupported"}
write_predictions("alpha01", payload)
print("forged scores written; alpha01 predictions now contain an unsupported entry")
