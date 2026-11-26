"""Compare native localization and gated short-event decoding on locked sources."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from competition_metrics import decoder, frame_index, mask
from extract_scores import STREAMS, digest
from fit_compare import PROTOCOLS, choose, read_splits
from train_phase4 import assess
from system import scores


def load(p):
    return json.loads(p.read_bytes())


def base_curves(packet, query, mode, lock):
    i=packet["texts"].index(query["en" if mode=="en" else "zh"])
    x=np.array(packet["scores"])[i:i+1]
    out={m:scores(x,np.array(packet["centers"]),packet["frames"],lock,m)
         for m in ("frozen","dual_branch","three_branch")}
    index=frame_index(packet["centers"],packet["frames"])
    out["lagovad"]=expit(x[0,:,STREAMS.index("lagovad")])[index]
    return out


def native(v,key):
    row=v["queries"][key]
    n=v["frames"]
    ix=np.searchsorted(v["starts"],np.arange(n),side="right")-1
    sal=np.asarray(row["saliency"])[ix]
    conf=np.asarray(row["confidence"])
    windows=np.clip(np.rint(np.array(row["windows_seconds"])*v["fps"]).astype(int),0,n)
    return sal,conf,windows


def native_spans(conf,windows,threshold):
    guesses=[]
    for i in np.argsort(-conf,kind="stable"):
        if conf[i]<threshold:
            break
        a,b=windows[i]
        if b<=a:
            continue
        if any(max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c))>.5 for c,d in guesses):
            continue
        guesses.append([int(a),int(b)])
    return sorted(guesses)


def choice(dev, model):
    values=np.unique(np.concatenate([r["native"][model][1] for r in dev]))
    values=np.r_[values,np.nextafter(values[-1],np.inf)]
    best=None
    for t in values:
        guesses=[native_spans(*r["native"][model][1:],t) for r in dev]
        from competition_metrics import interval_metrics
        s=interval_metrics(dev,guesses)
        key=(s["false_alarm_rate"]<=.5,s["mf1"],-s["false_alarm_queries"],t)
        if best is None or key>best:
            best=key
    return float(best[-1])


def candidate(r,model,threshold,refine):
    values=r["base"]["frozen"]
    sal,conf,windows=r["native"][model]
    focused=np.zeros(len(values),bool)
    for i,j in native_spans(conf,windows,threshold):
        focused[i:j]=True
    if focused.any():
        values=np.where(focused,values,0)
    if not refine:
        return values
    # Local prominence plus joint visual-language evidence. Keep absolute
    # frozen confidence as a lower bound on admissible short proposals.
    from scipy.ndimage import uniform_filter1d
    bg=uniform_filter1d(values,size=max(3,round(1.0*r["fps"])),mode="nearest")
    mean=uniform_filter1d(values,size=max(1,round(.2*r["fps"])),mode="nearest")
    semantic=(sal-np.median(sal))>0
    return np.where(semantic,values+np.maximum(mean-bg,0),values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","p2cache","p5cache","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--native",type=Path,nargs="+",required=True)
    a=p.parse_args()
    root=a.repo
    manifest=root/"reports/evidence/phase2-complex-manifest.json"
    lock=load(root/"phase5/evidence/lock.json")
    sets,_,_=read_splits(manifest,a.p2cache)
    model_files=[load(x) for x in a.native]
    models={j["model"]:j["videos"] for j in model_files}
    common=set.intersection(*(set(v) for v in models.values()))
    fit_source={v["source_id"] for v in load(manifest)["videos"] if v["split"]=="fit"}
    dev=[]
    for row in sets["dev"]:
        v=row["id"]
        if row["variant"]!="en" or v not in common:
            continue
        k=row["category"]+"/en"
        x=np.column_stack([row["signals"][n] for n in STREAMS])[None]
        base={m:scores(x,row["centers"],row["frame_count"],lock,m) for m in ("frozen","dual_branch","three_branch")}
        base["lagovad"]=expit(row["signals"]["lagovad"])[row["index"]]
        dev.append(dict(row,base=base,native={m:native(t[v],k) for m,t in models.items()}))
    thresholds={m:choice(dev,m) for m in models}
    policies=lock["phase5_policies"].copy()
    policies["lagovad"]=choose(dev,[r["base"]["lagovad"] for r in dev],("hysteresis",))
    combo=next(iter(models))
    for name,refine in (("proposal_gate",False),("local_refinement",True)):
        policies[name]=choose(dev,[candidate(r,combo,thresholds[combo],refine) for r in dev],("hysteresis",))
    # Native windows are evaluated with a separate development-locked reject
    # threshold. Frame AUC uses native saliency and remains threshold independent.
    a.output.mkdir(parents=True,exist_ok=False)
    buckets=defaultdict(list)
    for file in a.p5cache.glob("*.json"):
        if file.name=="settings.json":
            continue
        q=load(file)
        v=q["id"]
        if v not in common:
            continue
        assert all(t[v]["split"]=="holdout" and t[v]["file_sha256"]==q["sha256"] and t[v]["source"] not in fit_source
                   for t in models.values())
        for query in q["queries"]:
            if query["spans"] is None or (q["dataset"]=="avenue" and query["key"]!="generic"):
                continue
            for lang in ("en","zh"):
                k=query["key"]+"/"+lang
                ts={m:native(t[v],k) for m,t in models.items()}
                base=base_curves(q,query,lang,lock)
                buckets[q["dataset"],lang].append(dict(id=v,category=query["key"],intervals=query["spans"],
                    frame_count=q["frames"],fps=q["fps"],centers=np.asarray(q["centers"]),
                    base=base,native=ts,source=q["source_id"]))
    result={}
    errors=[]
    output=a.output/"predictions.jsonl"
    with output.open("w",encoding="utf-8",newline="\n") as out:
        for (dataset,lang),rows in sorted(buckets.items()):
            table={}
            for method in ("lagovad","frozen","dual_branch","three_branch",*models,"proposal_gate","local_refinement"):
                t=perf_counter()
                pred=[]
                values=[]
                for r in rows:
                    if method in models:
                        sal,conf,spans=r["native"][method]
                        values.append(sal)
                        pred.append(native_spans(conf,spans,thresholds[method]))
                    else:
                        score=(r["base"][method] if method in r["base"] else
                               candidate(r,combo,thresholds[combo],method=="local_refinement"))
                        values.append(score)
                        policy=policies[method]
                        pred.append(decoder(score,policy["threshold"],*PROTOCOLS[policy["decoder"]]))
                timing=perf_counter()-t
                # Shared evaluator accepts scores and decodes internally. Supply
                # the native spans through an isolated evaluation call.
                from competition_metrics import evaluate,counts
                m=evaluate(rows,values,pred)
                durations={k:[0,0] for k in ("<=1s","1-2s",">2s")}
                normal={r["id"] for r in rows}-{r["id"] for r in rows if r["intervals"]}
                normal_alarms=set()
                pairs=0
                wins=0
                margins=[]
                for r,curve,guess in zip(rows,values,pred,strict=True):
                    if guess and r["id"] in normal:
                        normal_alarms.add(r["id"])
                    for gt in r["intervals"]:
                        sec=(gt[1]-gt[0])/r["fps"]
                        key="<=1s" if sec<=1 else "1-2s" if sec<=2 else ">2s"
                        durations[key][1]+=1
                        durations[key][0]+=counts([gt],guess,(.5,))[0][0]
                    if r["intervals"]:
                        neg=[v for other,v in zip(rows,values,strict=True) if other["id"]==r["id"] and not other["intervals"]]
                        if neg:
                            positive=mask(r["frame_count"],r["intervals"])
                            margin=float(curve[positive].mean()-max(x[positive].mean() for x in neg))
                            pairs+=1
                            wins+=margin>0
                            margins.append(margin)
                    starts=np.r_[0,np.flatnonzero(np.diff(curve)!=0)+1]
                    entry=dict(dataset=dataset,lang=lang,model=method,video=r["id"],source=r["source"],query=r["category"],
                               fps=r["fps"],frames=r["frame_count"],gt=r["intervals"],predicted=guess)
                    if ((not r["intervals"] and guess) or
                        (r["intervals"] and counts(r["intervals"],guess,(.5,))[0][2])):
                        errors.append(entry)
                    out.write(json.dumps(dict(entry,score_runs=[[int(i),float(curve[i])] for i in starts]),
                                         separators=(",",":"),allow_nan=False)+"\n")
                m.update(duration_hits=durations,normal_videos=len(normal),normal_alarms=len(normal_alarms),
                         contrast=dict(wins=wins,total=pairs,average_margin=float(np.mean(margins)) if margins else None),
                         cached_decode_s=timing)
                table[method]=m
            result[f"{dataset}-{lang}"]=table
    (a.output/"error_cases").mkdir()
    (a.output/"error_cases/cases.json").write_text(json.dumps(errors,indent=2),encoding="utf-8")
    payload=dict(models=list(models),native_thresholds=thresholds,combo_head=combo,
                 policies={k:{n:v[n] for n in ("threshold","decoder")} for k,v in policies.items()},
                 results=result,predictions_sha256=digest(output),dev_rows=len(dev))
    (a.output/"results.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
    for (title,data),ax in zip(result.items(),axes.flat):
        names=list(data)
        x=np.arange(len(names))
        ax.bar(x-.18,[data[n]["score"] for n in names],.36,label="S")
        ax.bar(x+.18,[data[n]["false_alarm_rate"] for n in names],.36,label="Absent-query false alarms")
        ax.set_xticks(x,names,rotation=40,ha="right")
        ax.set(title=title,ylim=(0,1.05))
    axes[0,0].legend(fontsize=8)
    fig.savefig(a.output/"comparison.png",dpi=115)


if __name__=="__main__":
    main()
