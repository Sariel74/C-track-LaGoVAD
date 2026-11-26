"""Candidate union, evidence reranking and development-only policy selection."""
from itertools import product

import numpy as np
from scipy.special import expit

from competition_metrics import decoder, frame_index, interval_metrics
from extract_scores import STREAMS
from fit_compare import PROTOCOLS
from system import scores

COMBINATIONS = {
    "lago_qd": ("lagovad", ("qd",)),
    "lago_uni": ("lagovad", ("uni",)),
    "lago_qd_uni": ("lagovad", ("qd", "uni")),
    "final_union": ("frozen", ("qd", "uni")),
}


def curves(matrix,centers,frames,lock):
    index=frame_index(centers,frames)
    query=expit(matrix[:,:,STREAMS.index("lagovad")]).mean(0)[index]
    prior=expit(matrix[:,:,STREAMS.index("anomaly_prior")]).mean(0)[index]
    return dict(lagovad=query,lago_query=query,prior=prior,
                frozen=scores(matrix,centers,frames,lock,"frozen"))


def iou(a,b,c,d):
    return max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c))


def native(video,key):
    row=video["queries"][key]
    frames=video["frames"]
    index=np.searchsorted(video["starts"],np.arange(frames),side="right")-1
    windows=np.clip(np.rint(np.asarray(row["windows_seconds"])*video["fps"]).astype(int),0,frames)
    return np.asarray(row["saliency"])[index],np.asarray(row["confidence"]),windows


def native_spans(conf,windows,threshold):
    guesses=[]
    for i in np.argsort(-conf,kind="stable"):
        if conf[i]<threshold:
            break
        a,b=map(int,windows[i])
        if b>a and all(iou(a,b,c,d)<=.5 for c,d in guesses):
            guesses.append([a,b])
    return sorted(guesses)


def baseline(row,model,policies):
    p=policies[model]
    return decoder(row["base"][model],p["threshold"],*PROTOCOLS[p["decoder"]])


def evidence(row,span):
    a,b=span
    return np.array([np.mean(row["base"][key][a:b]) for key in ("prior","lago_query","frozen")])


def proposals(row,heads,top,anchor):
    for name in heads:
        _,conf,windows=row["native"][name]
        order=np.argsort(-conf,kind="stable")
        for j in order[:top]:
            a,b=map(int,windows[j])
            if b<=a:
                continue
            if anchor:
                width=max(1,round(.6*row["fps"]))
                peak=a+int(np.argmax(row["base"]["frozen"][a:b]))
                a=max(a,peak-width//2)
                b=min(b,a+width)
            yield (a,b),name,float(conf[j])


def fuse(row,method,policy,config):
    base,heads=COMBINATIONS[method]
    kept=[dict(frames=s,sources=[base],confidence=float(max(row["base"][base][slice(*s)])),
               confidence_type="baseline_score") for s in baseline(row,base,policy)]
    denominator=np.asarray(config["scale"])
    weighted=[]
    for span,head,native_conf in proposals(row,heads,config["top"],config["anchor"]):
        terms=(evidence(row,span)-config["center"])/denominator
        score=float(terms@config["weights"])
        if score>=config["floor"]:
            weighted.append((score,span,head,native_conf))
    for score,(a,b),head,native_conf in sorted(weighted,reverse=True):
        match=next((x for x in kept if iou(a,b,*x["frames"])>=.5),None)
        if match is not None:
            match["sources"]=sorted(set(match["sources"]+[head]))
        else:
            kept.append(dict(frames=[a,b],sources=[head],confidence=float(1/(1+np.exp(-np.clip(score,-60,60)))),
                             confidence_type="rerank_score",proposal_confidence=native_conf))
    return sorted(kept,key=lambda o:o["frames"])


def calibrate(dev,method,policy):
    base,heads=COMBINATIONS[method]
    base_metrics=interval_metrics(dev,[baseline(r,base,policy) for r in dev])
    evidence_matrix=np.stack([evidence(r,s) for r in dev for s,_,_ in proposals(r,heads,5,False)])
    center=np.median(evidence_matrix,axis=0)
    scale=np.maximum(np.quantile(evidence_matrix,.75,axis=0)-np.quantile(evidence_matrix,.25,axis=0),1e-5)
    best=None
    for top,anchor,weights in product((1,3,5),(False,True),((1/3,)*3,(.2,.4,.4),(.4,.3,.3))):
        cfg=dict(center=center.tolist(),scale=scale.tolist(),top=top,anchor=anchor,weights=weights)
        values=[(evidence(r,s)-center)/scale@weights for r in dev for s,_,_ in proposals(r,heads,top,anchor)]
        grid=np.unique(np.quantile(values,np.linspace(0,1,15)))
        for floor in (*grid,float(max(values)+1)):
            cfg["floor"]=float(floor)
            spans=[sorted(x["frames"] for x in fuse(r,method,policy,cfg)) for r in dev]
            stats=interval_metrics(dev,spans)
            hits=stats["iou"]["0.5"]["recall"]
            key=(stats["false_alarm_queries"]<=base_metrics["false_alarm_queries"],stats["mf1"],hits,
                 -stats["false_alarm_queries"],-top,not anchor,floor)
            if best is None or key>best[0]:
                best=key,dict(cfg),stats
    return best[1],best[2]


def decisions(row,policies,native_thresholds):
    output={}
    for model in ("frozen","lagovad"):
        spans=baseline(row,model,policies)
        output[model]=[dict(frames=s,sources=[model],confidence=float(max(row["base"][model][slice(*s)])),
                            confidence_type="baseline_score") for s in spans]
    for model in ("qd","uni"):
        if model in row["native"]:
            _,conf,windows=row["native"][model]
            selected=native_spans(conf,windows,native_thresholds[model])
            output[model]=[dict(frames=s,sources=[model],confidence=max(float(c) for c,w in zip(conf,windows,strict=True)
                            if np.array_equal(s,w)),confidence_type="native_score") for s in selected]
    return output
