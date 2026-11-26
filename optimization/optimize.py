"""Short proposals, normal evidence and three decision strategies."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import expit

from competition_metrics import decoder, frame_index, interval_metrics
from extract_scores import STREAMS
from fit_compare import PROTOCOLS
from fusion import curves, iou

NORMAL=("People carry on with ordinary activities appropriate to this scene.",
        "人们继续进行符合这个场景的日常活动。")
METHODS=("rerank","weighted","cascade")


def evidence(matrix, normal, centers, frames, lock, fps, native):
    base=curves(matrix,centers,frames,lock)
    ix=frame_index(centers,frames)
    comparisons=[]
    for key in ("clip","xclip","siglip2"):
        j=STREAMS.index(key)
        # Explicitly compare the task query with the stronger of the normal references.
        comparisons.append((matrix[:,:,j].mean(0)-normal[:,:,j].max(0))[ix])
    return dict(frozen=base["frozen"], prior=base["prior"], text=np.array(comparisons),
                native=native, fps=fps)


def scale(dev):
    x=np.concatenate([np.vstack((r["prior"],r["text"],r["frozen"])) for r in dev],axis=1)
    return {"center":np.median(x,axis=1).tolist(),
            "scale":np.maximum(np.quantile(x,.75,axis=1)-np.quantile(x,.25,axis=1),1e-6).tolist()}


def prepare(row, norm, baseline_policy):
    features=np.vstack((row["prior"],row["text"],row["frozen"]))
    z=(features-np.asarray(norm["center"])[:,None])/np.asarray(norm["scale"])[:,None]
    prior=z[0]
    text=z[1:4].mean(0)
    frozen=z[4]
    mean=np.vstack((prior,text,frozen))
    weighted=.35*prior+.35*text+.30*frozen
    fps=row["fps"]
    base=decoder(row["frozen"],baseline_policy["threshold"],*PROTOCOLS[baseline_policy["decoder"]])
    n=len(prior)
    proposals={tuple(s):{"frozen"} for s in base}
    for name,(_,conf,windows) in row["native"].items():
        for j in np.argsort(-conf,kind="stable")[:3]:
            a,b=map(int,windows[j])
            if b>a:
                proposals.setdefault((a,b),set()).add(name)
    for seconds in (.36,.72,1.44):
        width=max(2,round(seconds*fps))
        filtered=uniform_filter1d(weighted,size=width,mode="nearest")
        background=uniform_filter1d(weighted,size=max(3,round(2*fps)),mode="nearest")
        prominence=filtered-background
        peaks=find_peaks(prominence,distance=max(1,width//2))[0]
        peaks=np.unique(np.r_[peaks,np.argmax(prominence)])
        for peak in sorted(peaks,key=lambda i:(-prominence[i],i))[:5]:
            a=max(0,min(int(peak)-width//2,n-width))
            b=min(n,a+width)
            proposals.setdefault((a,b),set()).add("local")
    bag=[]
    for (a,b),source in proposals.items():
        evidence=mean[:,a:b].mean(1)
        bag.append((a,b,sorted(source),evidence,float(weighted[a:b].mean())))
    return dict(row,weighted=weighted,candidates=bag,base=base)


def predict(row,method,config):
    if method=="weighted":
        spans=decoder(row["weighted"],config["threshold"],max(1,round(.20*row["fps"])),.85,0)
        # The independent baseline remains the fallback when the weighted path abstains.
        return spans or row["base"]
    found=[]
    for a,b,sources,terms,joint in row["candidates"]:
        original="frozen" in sources
        if method=="cascade":
            accept=terms[0]>=config["prior_floor"] and terms[1]>=config["text_floor"]
        else:
            accept=joint>=config["threshold"]
        if original and not accept:
            # Only explicit normal evidence may suppress an original candidate.
            accept=terms[1]>=config["fallback_floor"]
        if accept:
            found.append((original,joint,a,b))
    kept=[]
    for _,_,a,b in sorted(found,reverse=True):
        if all(iou(a,b,c,d)<.5 for c,d in kept):
            kept.append([a,b])
    return sorted(kept)


def fit(dev,method):
    values=np.concatenate([r["weighted"] for r in dev])
    cand=np.array([x[3] for r in dev for x in r["candidates"]])
    configs=[]
    if method=="weighted":
        configs=[dict(threshold=float(t)) for t in np.quantile(values,np.linspace(.5,1,16))]
    elif method=="rerank":
        configs=[dict(threshold=float(t),fallback_floor=f) for t in np.quantile(values,np.linspace(.65,1,13))
                 for f in (-100.,-.75,0.)]
    else:
        configs=[dict(prior_floor=float(a),text_floor=float(b),fallback_floor=f)
                 for a in np.quantile(cand[:,0],(.5,.75,.9))
                 for b in np.quantile(cand[:,1],(.5,.75,.9))
                 for f in (-100.,-.75,0.)]
    baseline_fp=interval_metrics(dev,[r["base"] for r in dev])["false_alarm_queries"]
    top=None
    for cfg in configs:
        stats=interval_metrics(dev,[predict(r,method,cfg) for r in dev])
        fp=stats["false_alarm_queries"]
        key=(fp<=baseline_fp,stats["mf1"],-fp,stats["iou"]["0.5"]["recall"])
        if top is None or key>top[0]:
            top=(key,cfg,stats)
    return top[1:]


def run_live(matrix, normal, centers, frames, lock, fps, native, config, method):
    if tuple(config["normal"]) != NORMAL:
        raise ValueError("Normal reference prompts differ from the locked policy")
    row=prepare(evidence(matrix,normal,centers,frames,lock,fps,native),
                config["normalization"],config["baseline_policy"])
    spans=predict(row,method,config["methods"][method])
    events=[]
    for a,b in spans:
        source={"weighted"} if method=="weighted" else {method}
        for left,right,origin,_,_ in row["candidates"]:
            if (left,right)==(a,b):
                source.update(origin)
        events.append(dict(frames=[a,b],sources=sorted(source),
                           confidence=float(expit(row["weighted"][a:b].mean())),
                           confidence_type="normalized_ranking_score"))
    return events,row["weighted"],row["text"].mean(0)
