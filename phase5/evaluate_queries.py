"""Calibrate two small models on the existing fit/dev split and score locked video queries."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import expit

from competition_metrics import frame_index, mask
from extract_scores import STREAMS, digest
from fit_compare import choose, read_splits
from train_phase4 import assess
from query_experiment import MODES
from system import MODELS, predict, scores


def fit(rows, names):
    x=np.concatenate([np.column_stack([r["signals"][n] for n in names]) for r in rows])
    y=np.concatenate([mask(r["frame_count"],r["intervals"])[r["centers"]] for r in rows]).astype(float)
    mean=x.mean(0)
    scale=np.maximum(x.std(0),1e-7)
    x=np.column_stack(((x-mean)/scale,np.ones(len(x))))
    w=np.where(y,.5/y.sum(),.5/(1-y).sum())

    def objective(p):
        logits=x@p
        loss=w@(np.logaddexp(0,logits)-y*logits)+.04*(p[:-1]@p[:-1])
        grad=x.T@(w*(expit(logits)-y))
        grad[:-1]+=.08*p[:-1]
        return loss,grad

    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    return dict(mean=mean.tolist(),scale=scale.tolist(),weight=opt.x[:-1].tolist(),intercept=float(opt.x[-1]))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("lock","street_manifest","street_cache","input","output"):
        ap.add_argument(n,type=Path)
    a=ap.parse_args()
    frozen=json.loads(a.lock.read_bytes())
    lock=dict(**frozen,phase5={})
    sets,_,identity=read_splits(a.street_manifest,a.street_cache)
    if any(identity[k]!=lock["cache"][k] for k in ("manifest","score_code","xclip","siglip2","streams")):
        raise ValueError("Fit cache and frozen baseline differ")
    fit_rows=[r for r in sets["fit"] if r["variant"]=="en"]
    dev=[r for r in sets["dev"] if r["variant"]=="en"]
    names=["siglip2","anomaly_prior","lagovad"]
    policy={"frozen":lock["policies"][lock["dev_selected"]]}
    for model,inputs in (("dual_branch",names),("three_branch",[*names,"xclip"])):
        lock["phase5"][model]={"adapter":fit(fit_rows,inputs),"inputs":inputs}
        values=[scores(np.column_stack([r["signals"][n] for n in STREAMS])[None],r["centers"],r["frame_count"],lock,model)
                for r in dev]
        policy[model]=choose(dev,values,("hysteresis",))
    lock["phase5_policies"]={n:{k:v[k] for k in ("threshold","decoder")} for n,v in policy.items()}
    a.output.mkdir(parents=True,exist_ok=False)

    settings=json.loads((a.input/"settings.json").read_bytes())
    curves=defaultdict(list)
    diagnostics=defaultdict(list)
    timings=defaultdict(list)
    for path in sorted(a.input.glob("*.json")):
        if path.name=="settings.json":
            continue
        rec=json.loads(path.read_bytes())
        data=rec["dataset"]
        centers=np.array(rec["centers"])
        matrix=np.array(rec["scores"])
        ix=frame_index(centers,rec["frames"])
        table={x:i for i,x in enumerate(rec["texts"])}
        timings[data].append({k:rec[k] for k in ("id","elapsed_seconds","timing")})
        for model in MODELS:
            for mode in (*MODES,"english_reference"):
                by_query={}
                for q in rec["queries"]:
                    prompts=[q["en"]] if mode=="english_reference" else settings["translations"][q["zh"]][mode]
                    x=matrix[[table[p] for p in prompts]]
                    by_query[q["key"]]=(scores(x,centers,rec["frames"],lock,model),x[:,:,].mean(0))
                    if q["spans"] is None or (data=="avenue" and q["key"]!="generic"):
                        continue
                    row=dict(id=rec["id"],frame_count=rec["frames"],intervals=q["spans"],fps=rec["fps"],centers=centers)
                    curves[(data,model,mode)].append((row,by_query[q["key"]][0],q["key"]))
                for q in rec["queries"]:
                    others=[q["pair"]] if "pair" in q else [k["key"] for k in rec["queries"] if k["spans"]==[]]
                    if not q["spans"] or not others:
                        continue
                    selector=mask(rec["frames"],q["spans"])
                    y,z=by_query[q["key"]]
                    differences={}
                    for n in ("siglip2","lagovad","xclip"):
                        j=STREAMS.index(n)
                        differences[n]=float(z[ix,j][selector].mean()-max(by_query[k][1][ix,j][selector].mean() for k in others))
                    diff=float(y[selector].mean()-max(by_query[k][0][selector].mean() for k in others))
                    short_hit=None
                    if "pair" in q:
                        hit=assess([dict(id=rec["id"],frame_count=rec["frames"],intervals=q["spans"],fps=rec["fps"],centers=centers)],
                                   lambda r:y,policy[model])[0]
                        short_hit=hit["durations"]["<=1s"]["hits"]
                    diagnostics[(data,model,mode)].append(dict(video=rec["id"],query=q["key"],margin=diff,
                                                              stream_margins=differences,short_hit=short_hit))
    report={}
    archive=a.output/"predictions.jsonl"
    with archive.open("w",encoding="utf-8",newline="\n") as out:
        for key,values in sorted(curves.items()):
            dataset,model,mode=key
            rows=[dict(r,number=i) for i,(r,_,_) in enumerate(values)]
            elapsed=perf_counter()
            metrics,_,guesses=assess(rows,lambda r:values[r["number"]][1],policy[model])
            measured=perf_counter()-elapsed
            pairs=diagnostics[key]
            contrast={n:sum(p["stream_margins"][n]>0 for p in pairs) for n in ("siglip2","lagovad","xclip")}
            details=dict(total=len(pairs),wins=sum(p["margin"]>0 for p in pairs),
                         mean_margin=float(np.mean([p["margin"] for p in pairs])) if pairs else None,
                         stream_wins=contrast,pairs=pairs,exact_event_short_hits=sum(p["short_hit"] or 0 for p in pairs))
            report.setdefault(dataset,{}).setdefault(model,{})[mode]=dict(metrics=metrics,contrast=details,
                                                                        evaluation_seconds=measured)
            for (r,c,q),guess in zip(values,guesses,strict=True):
                starts=np.r_[0,np.flatnonzero(np.diff(c)!=0)+1]
                out.write(json.dumps(dict(dataset=dataset,model=model,mode=mode,video=r["id"],query=q,
                    frames=r["frame_count"],gt=r["intervals"],predicted=guess,
                    scores=[[int(i),float(c[i])] for i in starts]),separators=(",",":"))+"\n")
    result=dict(translation=settings,results=report,timings=timings,development={n:policy[n] for n in MODELS},
                predictions_sha256=digest(archive))
    for filename,content in (("results.json",result),("lock.json",lock)):
        (a.output/filename).write_bytes((json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for (data,models),ax in zip(sorted(report.items()),axes,strict=True):
        x=np.arange(len(MODES))
        for i,m in enumerate(MODELS):
            ax.bar(x+(i-1)*.23,[models[m][mode]["metrics"]["score"] for mode in MODES],.23,label=m)
        ax.set(title=data,ylim=(0,1),ylabel="S")
        ax.set_xticks(x,MODES,rotation=25)
    axes[0].legend(fontsize=8)
    fig.savefig(a.output/"comparison.png",dpi=130)


if __name__=="__main__":
    main()
