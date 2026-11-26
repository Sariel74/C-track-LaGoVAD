"""Compare query matching on the subject-disjoint KTH d1 action subset."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torchmetrics.functional.classification import binary_auroc, binary_average_precision

from diagnostic_run import extract_video, timed_cuda, verify_tensor
from official_entry import ROOT, load_released_model
from src.models import clip
from workspace import verify_author, verify_weights

PROMPTS={
    'walking':'A person is walking at an ordinary pace.',
    'jogging':'A person is jogging at a moderate pace.',
    'running':'A person is running quickly.',
}
QUERIES=('walking','running')
METHODS=('clip','lagovad','clip_contrast','clip_mean3','clip_contrast_mean3')
IOU=0.5


def scoring(features, text, model):
    features=torch.as_tensor(features,device='cuda:0',dtype=torch.float32)
    cosine=(F.normalize(features,dim=1)@text.T).cpu().numpy()
    result={}
    for query in QUERIES:
        idx=list(PROMPTS).index(query)
        rivals=np.delete(cosine,idx,axis=1)
        a=cosine[:,idx]
        b=a-rivals.max(axis=1)
        def smooth(values):
            return np.convolve(np.pad(values,(1,1),mode='edge'),[1/3]*3,mode='valid')
        sequence=[]
        for offset in range(0,len(features),512):
            x=features[offset:offset+512]
            batch={'v_feat':x[None],'v_feat_l':torch.tensor([len(x)],device='cuda:0')}
            output=model(batch=batch,query_captions=[PROMPTS[query]])['cap_bin_logits'].sigmoid()
            verify_tensor(output,(1,len(x)))
            sequence.extend(output[0].float().cpu().tolist())
        result[query]=dict(zip(METHODS,(a,np.asarray(sequence),b,smooth(a),smooth(b))))
    return result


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


def get_clip(row,root,vision,model,text):
    video=root/'videos'/row['video']
    with video.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=row['sha256']:
            raise ValueError(f'Bad source archive member: {video.name}')
    timing={}
    f,ids,pts=extract_video(video,vision,timing)
    frames=timing['decord_frames']
    known=np.zeros(frames,dtype=bool)
    for a,b in row['spans_original_1_based_closed']:
        if a<1 or b<a or b>frames:
            raise ValueError(f'Published span outside decodable video: {video.name} {a} {b} / {frames}')
        known[a-1:b]=True
    if not known.any():
        raise ValueError(f'No published labeled frames: {video.name}')
    curves,seconds=timed_cuda(torch,scoring,f,text,model)
    bounds=(np.asarray(ids[1:])+np.asarray(ids[:-1]))/2
    index=np.searchsorted(bounds,np.arange(frames),side='right')
    summary={**row,'frames':frames,'sampled_frames':len(ids),'known_frames':int(known.sum()),
             'decode_s':timing['decode_s'],'clip_s':timing['clip_s'],'scoring_s':seconds,
             'peak_mib':torch.cuda.max_memory_allocated()/2**20}
    print(json.dumps(summary,allow_nan=False),flush=True)
    results=[{**row,'query':q,'target':known & (row['action']==q),'known':known,
              'scores':{name:curve[index] for name,curve in curves[q].items()}} for q in QUERIES]
    return results,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=args.output
    result.mkdir(parents=True,exist_ok=False)
    source=json.loads((args.data/'manifest.json').read_text())
    author=verify_author()
    verify_weights()
    torch.cuda.set_device(0)
    rows={'dev':[],'holdout':[]}
    runtimes=[]
    t0=perf_counter()
    with torch.inference_mode():
        vision,_=clip.load(str(ROOT/'ckpts/ViT-B-16.pt'),device='cuda:0',jit=True)
        text=F.normalize(vision.encode_text(clip.tokenize(list(PROMPTS.values())).to('cuda:0')).float(),dim=-1)
        model=load_released_model()
        for row in source['rows']:
            metrics,timing=get_clip(row,args.data,vision,model,text)
            rows[row['split']].extend(metrics)
            runtimes.append(timing)
    summary={}
    for method in METHODS:
        all_dev=np.concatenate([r['scores'][method][r['known']] for r in rows['dev']])
        trials=np.unique(np.r_[np.quantile(all_dev,np.linspace(0,1,41)),np.inf])
        ranked=[(interval_metrics(rows['dev'],method,t),float(t)) for t in trials]
        dev,threshold=max(ranked,key=lambda r:(r[0]['f1'],r[0]['precision'],r[1]))
        if not np.isfinite(threshold):
            threshold=float(np.nextafter(np.max(all_dev).astype(np.float64),np.inf))
        summary[method]={'dev':{**rank_metrics(rows['dev'],method),**dev},'dev_threshold':threshold}
    locked=max(METHODS,key=lambda name:(summary[name]['dev']['f1'],summary[name]['dev']['precision']))
    for method,record in summary.items():
        record['holdout']={**rank_metrics(rows['holdout'],method),
                           **interval_metrics(rows['holdout'],method,record['dev_threshold'])}
    stats={'source':source['source'],'annotation_sha256':source['annotation_sha256'],'author':author,
           'prompts':PROMPTS,'queries':QUERIES,'interval_iou':IOU,'dev_selected':locked,'methods':summary,
           'wall_seconds':perf_counter()-t0,'peak_mib':max(r['peak_mib'] for r in runtimes),'per_video':runtimes}
    (result/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in stats.items() if k!='per_video'},allow_nan=False),flush=True)


if __name__=='__main__':
    main()
