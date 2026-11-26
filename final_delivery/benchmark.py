"""Replay shared clips with untouched baseline curves and interval-union ablations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from competition_metrics import evaluate, mask
from extract_scores import STREAMS, digest
from fit_compare import read_splits
from fusion import COMBINATIONS, calibrate, curves, decisions, fuse, iou, native

LANG_MODES=("en","raw","direct","dual")


def load(path):
    return json.loads(path.read_bytes())


def make_row(row,base,native_outputs):
    return dict(row,base=base,native=native_outputs)


def metric(rows,signal,guesses):
    m=evaluate(rows,signal,guesses)
    bins={"<=1s":[0,0],"1-2s":[0,0],">2s":[0,0]}
    normal={r["id"] for r in rows}-{r["id"] for r in rows if r["intervals"]}
    errors=[]
    alarms=set()
    for r,spans in zip(rows,guesses,strict=True):
        if spans and r["id"] in normal:
            alarms.add(r["id"])
        for a,b in r["intervals"]:
            duration=(b-a)/r["fps"]
            key="<=1s" if duration<=1 else "1-2s" if duration<=2 else ">2s"
            best=max(((iou(a,b,c,d),c,d) for c,d in spans),default=(0,a,b))
            bins[key][1]+=1
            if best[0]>=.5:
                bins[key][0]+=1
                errors.append([abs(a-best[1])/r["fps"],abs(b-best[2])/r["fps"]])
    return dict(m, duration_hits=bins, normal_alarms=len(alarms),normal_videos=len(normal),
                boundary_mae_seconds=np.mean(errors,axis=0).tolist() if errors else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","street_cache","raw_cache","qd","uni","extra","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    repo=a.repo
    lock=load(repo/"phase5/evidence/lock.json")
    settings=load(a.raw_cache/"settings.json")
    old=load(repo/"phase6/evidence/results.json")
    native_thresholds=old["native_thresholds"]
    policies={n:old["policies"][n] for n in ("frozen","lagovad")}
    stored={n:load(x)["videos"] for n,x in (("qd",a.qd),("uni",a.uni))}
    translated={n:load(a.extra/f"{n}.json")["videos"] for n in stored}
    manifest=repo/"reports/evidence/phase2-complex-manifest.json"
    groups,_,_=read_splits(manifest,a.street_cache)
    dev=[make_row(r,curves(np.column_stack([r["signals"][n] for n in STREAMS])[None],
                            r["centers"],r["frame_count"],lock),
                  {n:native(v[r["id"]],r["category"]+"/en") for n,v in stored.items()})
         for r in groups["dev"] if r["variant"]=="en"]
    config={}
    dev_metrics={}
    for n in COMBINATIONS:
        config[n],dev_metrics[n]=calibrate(dev,n,policies)
    a.output.mkdir(parents=True,exist_ok=False)
    rules=dict(policies=policies,native_thresholds=native_thresholds,combinations=config,development=dev_metrics,
               frozen_lock_sha256=digest(repo/"phase5/evidence/lock.json"))
    (a.output/"lock.json").write_bytes((json.dumps(rules,indent=2)+"\n").encode())
    test_sources={v["id"]:v for files in (repo/"phase4/evidence/avenue.json",
                    repo/"reports/evidence/phase3-final-manifest.json",manifest) for v in load(files)["videos"]}
    development_sources={v["source_id"] for v in test_sources.values() if v["split"]!="holdout"}
    batches=defaultdict(list)
    for f in sorted(a.raw_cache.glob("*.json")):
        if f.name=="settings.json":
            continue
        rec=load(f)
        ident=rec["id"]
        meta=test_sources[ident]
        assert meta["split"]=="holdout" and meta["source_id"] not in development_sources
        assert all(v[ident]["file_sha256"]==meta["sha256"] for v in stored.values())
        for q in rec["queries"]:
            if q["spans"] is None or (rec["dataset"]=="avenue" and q["key"]!="generic"):
                continue
            for mode in LANG_MODES:
                texts=[q["en"]] if mode=="en" else settings["translations"][q["zh"]][mode]
                matrix=np.asarray(rec["scores"])[[rec["texts"].index(t) for t in texts]]
                centers=np.asarray(rec["centers"])
                n_out={}
                for n,v in stored.items():
                    if mode in ("en","raw"):
                        n_out[n]=native(v[ident],q["key"]+("/en" if mode=="en" else "/zh"))
                        continue
                    # Dual mode unions both heads' proposals, independently of their thresholds.
                    direct=native(translated[n][ident],q["key"]+("/direct" if mode=="direct" else "/normalized"))
                    if mode=="direct":
                        n_out[n]=direct
                    else:
                        zh=native(v[ident],q["key"]+"/zh")
                        n_out[n]=((zh[0]+direct[0])/2,np.r_[zh[1],direct[1]],np.concatenate((zh[2],direct[2])))
                row=dict(id=ident,category=q["key"],intervals=q["spans"],fps=rec["fps"],frame_count=rec["frames"])
                batches[rec["dataset"],mode].append(make_row(row,curves(matrix,centers,rec["frames"],lock),n_out))
    results={}
    path=a.output/"predictions.jsonl"
    with path.open("w",encoding="utf-8",newline="\n") as out:
        for (dataset,mode),rows in sorted(batches.items()):
            table={}
            computed=[]
            for r in rows:
                decisions_by_model=decisions(r,policies,native_thresholds)
                decisions_by_model.update({n:fuse(r,n,policies,config[n]) for n in COMBINATIONS})
                computed.append(decisions_by_model)
            for n in computed[0]:
                guesses=[[z["frames"] for z in d[n]] for d in computed]
                signal=[r["native"][n][0] if n in r["native"] else r["base"][COMBINATIONS.get(n,(n,))[0]] for r in rows]
                m=metric(rows,signal,guesses)
                margins=[]
                for r,s in zip(rows,signal,strict=True):
                    false=[x for o,x in zip(rows,signal,strict=True) if o["id"]==r["id"] and not o["intervals"]]
                    if r["intervals"] and false:
                        positive=mask(r["frame_count"],r["intervals"])
                        margins.append(float(s[positive].mean()-max(x[positive].mean() for x in false)))
                m["query_contrast"]={"wins":sum(x>0 for x in margins),"total":len(margins),
                                      "mean_margin":float(np.mean(margins)) if margins else None}
                table[n]=m
                for r,s,d in zip(rows,signal,computed,strict=True):
                    change=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1]
                    out.write(json.dumps(dict(dataset=dataset,mode=mode,model=n,video=r["id"],query=r["category"],
                       frames=r["frame_count"],gt=r["intervals"],predictions=d[n],
                       score_runs=[[int(i),float(s[i])] for i in change]),separators=(",",":"),allow_nan=False)+"\n")
            results[f"{dataset}-{mode}"]=table
    payload=dict(results=results,predictions_sha256=digest(path),development_queries=len(dev),
                 benchmark_videos=len({r["id"] for rows in batches.values() for r in rows}))
    (a.output/"results.json").write_bytes((json.dumps(payload,indent=2,allow_nan=False)+"\n").encode())
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for d,ax in zip(("avenue","indoor","street"),axes,strict=True):
        values=results[d+"-raw"]
        x=np.arange(len(values))
        ax.bar(x-.18,[v["score"] for v in values.values()],.36,label="S")
        ax.bar(x+.18,[v["false_alarm_rate"] for v in values.values()],.36,label="False alarm rate")
        ax.set_xticks(x,list(values),rotation=40,ha="right")
        ax.set(title=d,ylim=(0,1.05))
    axes[0].legend()
    fig.savefig(a.output/"comparison.png",dpi=125)


if __name__=="__main__":
    main()
