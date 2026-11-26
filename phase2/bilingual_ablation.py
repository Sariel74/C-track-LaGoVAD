"""Fit bilingual supervision with fixed architecture and compare English-only calibration on new IDs."""
import argparse
import json
from pathlib import Path

from competition_metrics import decoder,evaluate
from fit_compare import PROTOCOLS,choose,curve,fit,read_splits,save_predictions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("locked",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--negative-manifest",type=Path)
    parser.add_argument("--negative-cache",type=Path)
    args=parser.parse_args()
    splits,timing,identity=read_splits(args.manifest,args.cache)
    frozen=json.loads(args.locked.read_bytes())
    for key in ("xclip","siglip2","streams","device","torch"):
        if frozen["cache"][key] != identity[key]:
            raise ValueError(f"Checkpoint or backend difference {key}")
    train,dev,test=(splits[s] for s in ("fit","dev","holdout"))
    if (not identity.get("bilingual_fit") or any({r["variant"] for r in rows}!={"en","zh"} for rows in (train,dev))
            or any(not 15 <= int(r["id"].rsplit("-",1)[1]) <= 18 for r in test)):
        raise ValueError("Expected bilingual training and disjoint official 15–18 test inputs")
    if args.negative_manifest and args.negative_cache:
        controls,neg_timing,neg_identity=read_splits(args.negative_manifest,args.negative_cache,required=("holdout",))
        if not controls["holdout"] or any(row["intervals"] or not row["id"].startswith("adl-")
                                          for row in controls["holdout"]):
            raise ValueError("Expected an independent ADL-only negative cohort")
        for key in ("score_code","xclip","siglip2","streams","device","bilingual_fit"):
            if identity[key]!=neg_identity[key]:
                raise ValueError(f"Mismatched negative control score pipeline: {key}")
        test += controls["holdout"]
        timing += neg_timing
    elif args.negative_manifest or args.negative_cache:
        parser.error("Supply both negative-control inputs")
    model="fusion_temporal"
    if frozen["score_source"]!=model:
        raise ValueError("The control must use the same temporal head")
    updated={model:fit(train,True)}
    calibration=choose(dev,[curve(r,model,updated) for r in dev],("threshold",))
    control=frozen["policies"][frozen["dev_selected"]]
    args.output.mkdir(parents=True,exist_ok=False)
    lock=dict(dev_selected=model,score_source=model,adapters=updated,policies={model:calibration},cache=identity)
    (args.output/"locked.json").write_text(json.dumps(lock,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    outcomes={}
    for variant in ("en","alt_en","zh","alt_zh"):
        rows=[r for r in test if r["variant"]==variant]
        outcomes[variant]={}
        for name,heads,policy in (("english_only",frozen["adapters"],control),("bilingual",updated,calibration)):
            scores=[curve(r,model,heads) for r in rows]
            guessed=[decoder(c,policy["threshold"],*PROTOCOLS[policy["decoder"]]) for c in scores]
            outcomes[variant][name]=evaluate(rows,scores,guessed)
            output=args.output/f"{variant}-{name}"
            output.mkdir()
            save_predictions(output,rows,scores,guessed)
    summary=dict(**lock,results=outcomes,timings=timing,test_sources=sorted({r["id"] for r in test}))
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({q:{k:[m["roc_auc"],m["mf1"],m["score"],m["false_alarm_rate"]] for k,m in v.items()}
                      for q,v in outcomes.items()},indent=2))


if __name__=="__main__":
    main()
