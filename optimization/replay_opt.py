"""Calibrate on the original street development split and replay all four query modes."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from final_delivery.benchmark import metric
from extract_scores import STREAMS, digest
from fit_compare import read_splits
from fusion import curves, fuse, native, iou
from optimize import METHODS, NORMAL, evidence, fit, predict, prepare, scale

MODES=("en","raw","direct","normalized","dual")


def load(path):
    return json.loads(path.read_bytes())


def attach(record,meta,normal,matrix,native_inputs,lock,q):
    centers=np.asarray(record["centers"])
    if normal["sha256"]!=meta["sha256"] or not np.array_equal(normal["centers"],centers):
        raise ValueError("Normal reference cache and video disagree")
    fps=record["fps"]
    frames=record["frames"]
    row=dict(id=meta["id"],fps=fps,frame_count=frames,intervals=q["spans"],category=q["key"])
    row.update(evidence(matrix,np.array(normal["scores"]),centers,frames,lock,fps,native_inputs))
    row["previous"]=dict(fps=fps,native=native_inputs,base=curves(matrix,centers,frames,lock))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("repo","street_cache","queries","normal","qd","uni","translated","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    root=a.repo
    lock=load(root/"phase5/evidence/lock.json")
    prior=load(root/"final_delivery/evidence/lock.json")
    policy=prior["policies"]["frozen"]
    heads={k:load(path)["videos"] for k,path in (("qd",a.qd),("uni",a.uni))}
    translated={k:load(a.translated/f"{k}.json")["videos"] for k in heads}
    manifest=root/"reports/evidence/phase2-complex-manifest.json"
    manifests=[manifest,root/"phase4/evidence/avenue.json",root/"reports/evidence/phase3-final-manifest.json"]
    meta={r["id"]:r for m in manifests for r in load(m)["videos"]}
    groups,_,_=read_splits(manifest,a.street_cache)
    dev=[]
    for r in groups["dev"]:
        if r["variant"]!="en":
            continue
        ident=r["id"]
        name=r["category"]
        tx={k:native(v[ident],name+"/en") for k,v in heads.items()}
        rec=dict(frames=r["frame_count"],fps=r["fps"],centers=r["centers"])
        matrix=np.column_stack([r["signals"][k] for k in STREAMS])[None]
        dev.append(attach(rec,meta[ident],load(a.normal/f"{ident}.json"),matrix,tx,lock,
                          dict(spans=r["intervals"],key=name)))
    norm=scale(dev)
    dev=[prepare(r,norm,policy) for r in dev]
    selected={m:fit(dev,m) for m in METHODS}
    configs={m:x[0] for m,x in selected.items()}
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(normal=NORMAL,normalization=norm,methods=configs,development={k:v[1] for k,v in selected.items()},
               baseline_policy=policy,split_hashes={m.name:digest(m) for m in manifests})
    def save(path,data):
        path.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    save(a.output/"lock.json",state)
    sets=defaultdict(list)
    timings={}
    texts=load(a.queries/"settings.json")["translations"]
    dev_sources={v["source_id"] for v in meta.values() if v["split"]!="holdout"}
    for packet in sorted(a.queries.glob("*.json")):
        if packet.stem=="settings":
            continue
        rec=load(packet)
        name=rec["id"]
        video=meta[name]
        assert video["split"]=="holdout" and video["source_id"] not in dev_sources and rec["sha256"]==video["sha256"]
        assert all(g[name]["file_sha256"]==video["sha256"] for g in (*heads.values(),*translated.values()))
        normals=load(a.normal/f"{name}.json")
        timings[name]={"dataset":rec["dataset"],"normal_cache_seconds":normals["seconds"],
                       "phase5_batch_seconds":rec["elapsed_seconds"]}
        indexed=np.asarray(rec["scores"])
        text_idx={p:i for i,p in enumerate(rec["texts"])}
        for q in rec["queries"]:
            if q["spans"] is None or (rec["dataset"]=="avenue" and q["key"]!="generic"):
                continue
            category=q["key"]
            for mode in MODES:
                p=[q["en"]] if mode=="en" else texts[q["zh"]][mode]
                raw=indexed[[text_idx[t] for t in p]]
                proposals={}
                for head,v in heads.items():
                    if mode in ("en","raw"):
                        proposals[head]=native(v[name],category+("/en" if mode=="en" else "/zh"))
                    else:
                        t=native(translated[head][name],category+("/direct" if mode=="direct" else "/normalized"))
                        if mode=="dual":
                            z=native(v[name],category+"/zh")
                            t=((t[0]+z[0])/2,np.r_[t[1],z[1]],np.concatenate((t[2],z[2])))
                        proposals[head]=t
                row=attach(rec,video,normals,raw,proposals,lock,q)
                sets[rec["dataset"],mode].append(prepare(row,norm,policy))
    results={}
    errors=[]
    fixed_rejection={}
    with (a.output/"predictions.jsonl").open("w",encoding="utf-8",newline="\n") as f:
        for (dataset,mode),rows in sorted(sets.items()):
            report={}
            for name in ("frozen","previous_union",*METHODS):
                start=perf_counter()
                if name=="frozen":
                    prediction=[r["base"] for r in rows]
                elif name=="previous_union":
                    prediction=[[x["frames"] for x in fuse(r["previous"],"final_union",prior["policies"],
                                                           prior["combinations"]["final_union"])] for r in rows]
                else:
                    prediction=[predict(r,name,configs[name]) for r in rows]
                seconds=perf_counter()-start
                signal=[r["weighted"] if name in METHODS else r["frozen"] for r in rows]
                report[name]=metric(rows,signal,prediction)
                report[name]["cached_decision_seconds"]=seconds
                if name in METHODS:
                    # Hold the fitted policy fixed and neutralize query-minus-normal
                    # evidence to isolate its effect on decisions.
                    neutral=[]
                    for r in rows:
                        ablated=dict(r,text=np.broadcast_to(np.asarray(norm["center"])[1:4,None],r["text"].shape))
                        neutral.append(predict(prepare(ablated,norm,policy),name,configs[name]))
                    fixed_rejection.setdefault(f"{dataset}-{mode}",{})[name]=metric(rows,signal,neutral)
                for r,values,guess in zip(rows,signal,prediction,strict=True):
                    changes=np.r_[0,np.flatnonzero(np.diff(values)!=0)+1]
                    entry=dict(dataset=dataset,mode=mode,method=name,video=r["id"],query=r["category"],
                               fps=r["fps"],frames=r["frame_count"],gt=r["intervals"],predicted=guess)
                    misses=[dict(gt=[a,b],best_iou=max((iou(a,b,c,d) for c,d in guess),default=0))
                            for a,b in r["intervals"]]
                    if (not r["intervals"] and guess) or any(m["best_iou"]<.5 for m in misses):
                        errors.append(dict(entry,events=misses))
                    f.write(json.dumps(dict(entry,score_runs=[[int(i),float(values[i])] for i in changes]),
                                       separators=(",",":"),allow_nan=False)+"\n")
            results[f"{dataset}-{mode}"]=report
    save(a.output/"results.json",dict(results=results,fixed_policy_normal_ablation=fixed_rejection,
                                      timing=timings,development_queries=len(dev),
                                      prediction_sha256=digest(a.output/"predictions.jsonl")))
    save(a.output/"error_cases.json",errors)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for dataset,ax in zip(("street","indoor","avenue"),axes,strict=True):
        values=results[dataset+"-raw"]
        x=np.arange(len(values))
        ax.bar(x-.18,[m["score"] for m in values.values()],.36,label="S")
        ax.bar(x+.18,[m["false_alarm_rate"] for m in values.values()],.36,label="Absent-query alarms")
        ax.set(title=dataset,ylim=(0,1.05))
        ax.set_xticks(x,list(values),rotation=28)
    axes[0].legend()
    fig.savefig(a.output/"comparison.png",dpi=130)


if __name__=="__main__":
    main()
