"""Shared metrics for the person-disjoint KTH query experiment."""
import numpy as np
import torch
from torchmetrics.functional.classification import binary_auroc, binary_average_precision

PROMPTS={
    'walking':'A person is walking at an ordinary pace.',
    'jogging':'A person is jogging at a moderate pace.',
    'running':'A person is running quickly.',
}
QUERIES=('walking','running')
IOU=0.5


def spans(mask):
    changes=np.flatnonzero(np.diff(np.r_[0,mask,0].astype(np.int8)))
    return list(zip(changes[::2],changes[1::2]))


def matches(predicted,actual):
    edges=[]
    for i,(a,b) in enumerate(predicted):
        for j,(c,d) in enumerate(actual):
            overlap=max(0,min(b,d)-max(a,c))
            if overlap:
                iou=overlap/(b-a+d-c-overlap)
                if iou>=IOU:
                    edges.append((iou,i,j))
    used_pred,used_gt=set(),set()
    for _,i,j in sorted(edges,reverse=True):
        if i not in used_pred and j not in used_gt:
            used_pred.add(i)
            used_gt.add(j)
    tp=len(used_pred)
    return tp,len(predicted)-tp,len(actual)-tp


def interval_metrics(rows,method,threshold):
    counts=np.zeros(3,dtype=np.int64)
    false_normal=0
    negatives=0
    for item in rows:
        pred=spans((item['scores'][method]>=threshold)&item['known'])
        truth=spans(item['target'])
        counts+=matches(pred,truth)
        if not truth:
            negatives+=1
            false_normal+=bool(pred)
    tp,fp,fn=map(int,counts)
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),false_alarm_queries=false_normal,negative_queries=negatives)


def rank_metrics(rows,method):
    scores=torch.as_tensor(np.concatenate([r['scores'][method][r['known']] for r in rows]),dtype=torch.float32)
    labels=torch.as_tensor(np.concatenate([r['target'][r['known']] for r in rows]),dtype=torch.int64)
    if labels.min()==labels.max():
        raise ValueError('Both label classes are required')
    pairs=[r for r in rows if r['query']=='running']
    same_video={r['video']:{q:next(m for m in rows if m['video']==r['video'] and m['query']==q) for q in QUERIES}
                for r in pairs if r['action'] in QUERIES}
    wins=[]
    for pair in same_video.values():
        correct=next(iter(pair.values()))['action']
        other=next(q for q in QUERIES if q!=correct)
        a=float(pair[correct]['scores'][method][pair[correct]['known']].mean())
        b=float(pair[other]['scores'][method][pair[other]['known']].mean())
        wins.append(1 if a>b else 0.5 if a==b else 0)
    return dict(roc_auc=float(binary_auroc(scores,labels)),ap=float(binary_average_precision(scores,labels)),
                query_choice_accuracy=float(np.mean(wins)),query_choice_videos=len(wins),
                evaluated_frames=len(labels),positive_frames=int(labels.sum()))


def score_splits(rows, methods):
    summary={}
    for method in methods:
        all_dev=np.concatenate([r['scores'][method][r['known']] for r in rows['dev']])
        trials=np.unique(np.r_[np.quantile(all_dev,np.linspace(0,1,41)),np.inf])
        ranked=[(interval_metrics(rows['dev'],method,t),float(t)) for t in trials]
        dev,threshold=max(ranked,key=lambda r:(r[0]['f1'],r[0]['precision'],r[1]))
        if not np.isfinite(threshold):
            threshold=float(np.nextafter(np.max(all_dev).astype(np.float64),np.inf))
        summary[method]={'dev':{**rank_metrics(rows['dev'],method),**dev},'dev_threshold':threshold}
    locked=max(methods,key=lambda name:(summary[name]['dev']['f1'],summary[name]['dev']['precision']))
    for method,record in summary.items():
        record['holdout']={**rank_metrics(rows['holdout'],method),
                           **interval_metrics(rows['holdout'],method,record['dev_threshold'])}
    return summary, locked
