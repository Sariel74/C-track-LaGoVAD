"""Recompute archived metrics from stored per-frame predictions and interval lists."""
import argparse
import json
from pathlib import Path

import numpy as np

from competition_metrics import evaluate


def audit(root):
    summary = json.loads((root / "summary.json").read_bytes())
    result = {}
    for variant, group in summary["results"].items():
        for method, expected in group.items():
            folder = root / f"{variant}-{method}"
            rows = [json.loads(line) for line in (folder/"predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            with np.load(folder/"frame-scores.npz",allow_pickle=False) as scores:
                if set(scores.files) != {row["key"] for row in rows} or len(scores.files) != len(rows):
                    raise ValueError("Archived score keys and query rows disagree")
                actual = evaluate(rows,[scores[r["key"]] for r in rows],[r["predicted"] for r in rows])
            for key in ("mf1","roc_auc","ap","score","false_alarm_queries","negative_queries","frames","positive_frames"):
                if abs(actual[key]-expected[key])>2e-6:
                    raise ValueError(f"Archived metric differs at {variant}/{method}/{key}")
            if actual["iou"] != expected["iou"]:
                raise ValueError(f"IoU confusion counts differ at {variant}/{method}")
            result[f"{variant}/{method}"] = {k:actual[k] for k in ("roc_auc","ap","mf1","score","false_alarm_queries","negative_queries")}
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",nargs="+",type=Path)
    args=parser.parse_args()
    print(json.dumps({root.name:audit(root) for root in args.results},indent=2,allow_nan=False))
