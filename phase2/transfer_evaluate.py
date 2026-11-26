"""Apply a frozen configuration across datasets without adaptation or label-based tuning."""
import argparse
import json
from pathlib import Path

from competition_metrics import decoder, evaluate
from fit_compare import PROTOCOLS, curve, read_splits, save_predictions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("locked",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    splits,timing,identity=read_splits(args.manifest,args.cache,required=("holdout",))
    lock=json.loads(args.locked.read_bytes())
    for key in ("xclip","siglip2","streams","device","torch","score_code"):
        if lock["cache"][key]!=identity[key]:
            raise ValueError(f"Model or preprocessing differs for {key}")
    if lock["cache"]["manifest"]==identity["manifest"]:
        raise ValueError("Transfer needs a separate data manifest")
    args.output.mkdir(parents=True,exist_ok=False)
    results={}
    name=lock["dev_selected"]
    policy=lock["policies"][name]
    for variant in ("en","alt_en","zh","alt_zh"):
        rows=[r for r in splits["holdout"] if r["variant"]==variant]
        scores=[curve(r,lock["score_source"],lock["adapters"]) for r in rows]
        guessed=[decoder(c,policy["threshold"],*PROTOCOLS[policy["decoder"]]) for c in scores]
        results[variant]=evaluate(rows,scores,guessed)
        output=args.output/variant
        output.mkdir()
        save_predictions(output,rows,scores,guessed)
    summary=dict(source_manifest=lock["cache"]["manifest"],target_manifest=identity["manifest"],
                 model=name,score_source=lock["score_source"],threshold=policy["threshold"],results=results)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({key:{m:v[m] for m in ("roc_auc","mf1","score","false_alarm_rate")} for key,v in results.items()},
                     indent=2,allow_nan=False))


if __name__=="__main__":
    main()
