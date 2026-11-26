"""Test one label-free per-video score centering change on new held-out videos."""
import argparse
import json
from pathlib import Path

import numpy as np

from competition_metrics import decoder, evaluate
from fit_compare import PROTOCOLS, choose, curve, read_splits, save_predictions

BACKGROUND_QUANTILE = 0.2


def adjusted(scores):
    return [item - np.quantile(item, BACKGROUND_QUANTILE) for item in scores]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("locked",type=Path)
    parser.add_argument("development_manifest",type=Path)
    parser.add_argument("development_cache",type=Path)
    parser.add_argument("new_test_manifest",type=Path)
    parser.add_argument("new_test_cache",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    old,_,identity=read_splits(args.development_manifest,args.development_cache,required=("dev",))
    new,timings,new_identity=read_splits(args.new_test_manifest,args.new_test_cache,required=("holdout",))
    for key in ("score_code","xclip","siglip2","streams","device"):
        if identity[key]!=new_identity[key]:
            raise ValueError(f"Settings differ: {key}")
    if {r["id"] for r in new["holdout"]} & {r["id"] for rows in old.values() for r in rows}:
        raise ValueError("A new held-out ID appears in the starting dataset")
    locked=json.loads(args.locked.read_bytes())
    candidate=locked["score_source"]
    adapters=locked["adapters"]
    original=locked["policies"][locked["dev_selected"]]
    dev=old["dev"]
    control=choose(dev,adjusted([curve(row,candidate,adapters) for row in dev]),("threshold",))
    args.output.mkdir(parents=True,exist_ok=False)
    metadata={"base_candidate":candidate,"offset_quantile":BACKGROUND_QUANTILE,
              "original_threshold":original["threshold"],"offset_threshold":control["threshold"],
              "dev":control,"heldout_manifest_sha256":new_identity["manifest"]}
    (args.output/"locked.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    result={}
    for variant in ("en","alt_en","zh","alt_zh"):
        rows=[row for row in new["holdout"] if row["variant"]==variant]
        curves=[curve(row,candidate,adapters) for row in rows]
        result[variant]={}
        for method,scores,policy in (("frozen_absolute",curves,original),("relative_baseline",adjusted(curves),control)):
            guesses=[decoder(c,policy["threshold"],*PROTOCOLS[policy["decoder"]]) for c in scores]
            result[variant][method]=evaluate(rows,scores,guesses)
            folder=args.output/f"{variant}-{method}"
            folder.mkdir()
            save_predictions(folder,rows,scores,guesses)
    note=dict(**metadata,results=result,timings=timings)
    (args.output/"summary.json").write_text(json.dumps(note,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({variant:{name:[m["roc_auc"],m["mf1"],m["score"],m["false_alarm_rate"]]
                                for name,m in methods.items()} for variant,methods in result.items()},indent=2))


if __name__ == "__main__":
    main()
