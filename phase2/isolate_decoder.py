"""Separate the bounded head's score change from its dev-selected threshold."""
import argparse
import json
from pathlib import Path

import torch

from fit_compare import curve, read_splits
from temporal_head import Head, measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline","bounded","manifest","cache","external_manifest","external_cache","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    base = json.loads(args.baseline.read_bytes())
    bounded = json.loads(args.bounded.read_bytes())
    street, _, _ = read_splits(args.manifest,args.cache,required=("holdout",))
    indoor, _, _ = read_splits(args.external_manifest,args.external_cache,required=("holdout",))
    new = Head(base,bounded["heads"]["bounded_temporal"])
    scores={"frozen":lambda row:curve(row,base["score_source"],base["adapters"]),"bounded":new.predict}
    thresholds={"old":base["policies"][base["dev_selected"]],"new":bounded["policies"]["bounded_temporal"]}
    report={}
    for name,groups in (("street",street),("indoor",indoor)):
        rows=[r for r in groups["holdout"] if r["variant"]=="en"]
        report[name]={f"{k}_{t}":measure(rows,method,policy)[0]
                      for k,method in scores.items() for t,policy in thresholds.items()}
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(json.dumps({name:{k:[v["score"],v["false_alarm_queries"]] for k,v in a.items()}
                      for name,a in report.items()},indent=2))


if __name__=="__main__":
    main()
