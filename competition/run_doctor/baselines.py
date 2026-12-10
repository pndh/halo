"""No-model baselines on the same eval sets, scored with eval.py's scorer. CPU only, a few seconds.

  pip install git+https://github.com/pndh/rundoc     # for rundoc.rules
  python competition/run_doctor/baselines.py [--data DIR]

Rows: always "healthy"; rundoc's alert rules as shipped; the same rules with the loss-spike rule off
(chosen after seeing this eval, so optimistic for the rules). None of them forecasts.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval import DATA_REPO, FAULTS, SETS, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="local copy of the dataset (folder holding eval/)")
    a = ap.parse_args()
    from rundoc.rules import rules_watch
    if a.data:
        root = Path(a.data)
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(DATA_REPO, repo_type="dataset", allow_patterns=["eval/*"]))
    for name, rel in SETS.items():
        rows = [json.loads(line) for line in open(root / rel)]
        raw = [rules_watch(r["prompt"])["fault"] for r in rows]
        variants = {
            "always_healthy": [{"fault": "healthy"}] * len(rows),
            "rules_as_shipped": [{"fault": f if f in FAULTS else "healthy"} for f in raw],
            "rules_no_spike": [{"fault": "healthy" if f == "loss_spike" or f not in FAULTS else f} for f in raw],
        }
        for k, preds in variants.items():
            s = score(rows, preds)
            print(f"{name} {k:17s}", " ".join(f"{m}={v:.3f}" for m, v in s.items() if m != "valid_json"))


if __name__ == "__main__":
    main()
