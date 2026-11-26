"""Compare a development-locked frozen decoder with the archived production policy."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from competition_metrics import decoder, evaluate
from fit_compare import PROTOCOLS, choose, curve, read_splits
from train_phase4 import assess


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("lock","street_manifest","street_cache","avenue_manifest","avenue_cache","output"):
        ap.add_argument(n,type=Path)
    a=ap.parse_args()
    lock=json.loads(a.lock.read_bytes())
    street,_,identity=read_splits(a.street_manifest,a.street_cache)
    if any(identity[k]!=lock["cache"][k] for k in ("manifest","score_code","xclip","siglip2","streams")):
        raise ValueError("Street evaluation differs from the frozen lock")
    dev=[r for r in street["dev"] if r["variant"]=="en"]
    old=lock["policies"][lock["dev_selected"]]

    def frozen(r):
        return curve(r,lock["score_source"],lock["adapters"])

    def short_median(r):
        return median_filter(frozen(r),size=max(1,2*int(.08*r["fps"])+1),mode="nearest")

    methods={"frozen":frozen,"time_median":short_median,"point_threshold":frozen}
    scores={k:[f(r) for r in dev] for k,f in methods.items()}
    policies={"frozen":old,"time_median":choose(dev,scores["time_median"],("hysteresis",)),
              "point_threshold":choose(dev,scores["point_threshold"],("threshold",))}
    dev_stats={k:assess(dev,v,policies[k])[0] for k,v in methods.items()}
    selected=max(methods,key=lambda k:(dev_stats[k]["false_alarm_queries"]<=dev_stats["frozen"]["false_alarm_queries"],
                                        dev_stats[k]["score"]))
    avenue,_,_=read_splits(a.avenue_manifest,a.avenue_cache,required=("holdout",))
    result=dict(selected=selected,dev=dev_stats,policies={k:{p:y[p] for p in ("decoder","threshold")} for k,y in policies.items()},
                evaluation={})
    for scene,group in (("street",street["holdout"]),("avenue",avenue["holdout"])):
        for lang in ("en","zh"):
            rows=[r for r in group if r["variant"]==lang]
            result["evaluation"][f"{scene}-{lang}"]={k:assess(rows,f,policies[k])[0] for k,f in methods.items()}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
