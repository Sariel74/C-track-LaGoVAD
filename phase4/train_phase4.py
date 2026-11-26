"""Train CPU cross-attention and compare locked candidates on shared splits."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from competition_metrics import counts, decoder, evaluate, frame_index, mask
from extract_features import peak_rss_mib
from extract_scores import VARIANTS, digest
from fit_compare import PROTOCOLS, curve, read_splits, save_predictions
from temporal_head import Head
from train_matcher import Matcher, inputs, predict

MODES=("cross","margin","mine")
SEED=7
EPOCHS=50
RULES={**PROTOCOLS,"continuous":(12,.65,0)}


class Cross(nn.Module):
    def __init__(self, margin):
        super().__init__()
        self.margin=margin
        self.visual=nn.Linear(512,16)
        self.language=nn.Linear(768,16)
        self.attention=nn.MultiheadAttention(16,2,batch_first=True)
        self.temporal=nn.Conv1d(32,16,3,padding=1)
        self.head=nn.Linear(16,1)

    def match(self, visual, tokens, valid):
        language=self.language(tokens).expand(len(visual),-1,-1)
        attended,_=self.attention(visual,language,language,
                                  key_padding_mask=(~valid).expand(len(visual),-1),need_weights=False)
        fused=torch.cat((visual,attended),dim=-1)
        return self.head(F.gelu(self.temporal(fused.transpose(1,2))).mean(-1)).squeeze(-1)

    def forward(self, visual, query, query_mask, normal, normal_mask):
        visual=self.visual(visual)
        raw=self.match(visual,query,query_mask)
        return raw-self.match(visual,normal,normal_mask) if self.margin else raw


def rows_for(manifest, tokens, features=None):
    raw=manifest.read_bytes()
    meta=json.loads((tokens/"settings.json").read_bytes())
    if meta["manifest_sha256"] != sha256(raw).hexdigest():
        raise ValueError("Token cache manifest differs")
    if features:
        fm=json.loads((features/"settings.json").read_bytes())
        if fm["manifest"] != meta["manifest_sha256"] or any(fm[n]!=meta["backbones"][n] for n in ("xclip","siglip2")):
            raise ValueError("Visual cache identity differs")
    groups=defaultdict(list)
    timings={}
    source={}
    for v in json.loads(raw)["videos"]:
        if source.setdefault(v["source_id"],v["split"])!=v["split"] or v["id"] in timings:
            raise ValueError("Cross-split video source or duplicate ID")
        with np.load(tokens/f"{v['id']}.npz",allow_pickle=False) as a:
            keys=a["query_keys"].tolist()
            text=a["tokens"]
            valid=a["token_mask"]
            timings[v["id"]]=json.loads(a["timing"].item())
        with np.load((features or tokens)/f"{v['id']}.npz",allow_pickle=False) as a:
            embeds={n:a[n] for n in ("xframes","xclips","sframes","xtext","stext")}
            centers=a["centers"]
            if a["query_keys"].tolist()!=keys:
                raise ValueError("Embedding and token query order differ")
        qmap={q["category"]:q for q in v["queries"]}
        for i,(category,lang) in enumerate(keys):
            normal=-2 if lang.endswith("en") else -1
            tensors=tuple(torch.from_numpy(a) for a in (embeds["xframes"],text[i],valid[i],text[normal],valid[normal]))
            groups[v["split"]].append(dict(id=v["id"],category=category,variant=lang,text=qmap[category]["text"][lang],
                intervals=qmap[category]["intervals"],fps=v["fps"],frame_count=v["frame_count"],centers=centers,
                index=frame_index(centers,v["frame_count"]), cross=tensors,features=inputs(embeds,i,lang)))
    return groups,timings,meta


def fit(rows, mode):
    torch.manual_seed(SEED)
    m=Cross(mode!="cross")
    indices=[torch.tensor(mask(r["frame_count"],r["intervals"])[r["centers"]]) for r in rows]
    pos=sum(int(a.sum()) for a in indices)
    neg=sum(int((~a).sum()) for a in indices)
    if min(pos,neg)==0:
        raise ValueError("Training needs both classes")
    pairs=[(i,j) for i,y in enumerate(indices) if y.any() for j,z in enumerate(indices)
           if not z.any() and rows[i]["id"]==rows[j]["id"]]
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.05)
    losses=[]
    for _ in range(EPOCHS):
        opt.zero_grad()
        logits=[m(*r["cross"]) for r in rows]
        loss=sum(F.binary_cross_entropy_with_logits(s,y.float(),weight=torch.where(y,.5/pos,.5/neg),reduction="sum")
                 for s,y in zip(logits,indices,strict=True))
        if mode=="mine" and pairs:
            loss=loss+0.2*torch.stack([F.softplus(.5-logits[i][indices[i]].mean()+logits[j].max()) for i,j in pairs]).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return m.eval(),dict(loss=losses,positives=pos,negatives=neg,pairs=len(pairs),
                         parameters=sum(p.numel() for p in m.parameters()))


@torch.inference_mode()
def steps(model,row):
    return model(*row["cross"]).sigmoid().numpy().astype(np.float64)


def select(rows,scores,rule):
    grid=np.unique(np.quantile(np.concatenate(scores),np.linspace(0,1,41)))
    grid=np.r_[grid,np.nextafter(grid[-1],np.inf)]
    candidates=[]
    for threshold in grid:
        guesses=[decoder(x,threshold,*RULES[rule]) for x in scores]
        metric=evaluate(rows,scores,guesses)
        candidates.append((metric["mf1"],-metric["false_alarm_queries"],float(threshold),metric))
    _,_,threshold,metric=max(candidates,key=lambda x:x[:3])
    return dict(threshold=threshold,decoder=rule,metrics=metric)


def assess(rows,scorer,policy):
    start=perf_counter()
    scores=[scorer(r) for r in rows]
    guessed=[decoder(s,policy["threshold"],*RULES[policy["decoder"]]) for s in scores]
    seconds=perf_counter()-start
    stats=evaluate(rows,scores,guessed)
    bins={"<=1s":[0,0],"1-2s":[0,0],">2s":[0,0]}
    coverage={key:0 for key in bins}
    errors=[]
    all_ious=[]
    false_per_video=defaultdict(int)
    entirely_normal={r["id"] for r in rows}-{r["id"] for r in rows if r["intervals"]}
    for r,guess in zip(rows,guessed,strict=True):
        false_per_video[r["id"]]+=counts(r["intervals"],guess,(.5,))[0][1]
        for a,b in r["intervals"]:
            fps=r["fps"]
            duration=(b-a)/fps
            key="<=1s" if duration<=1 else "1-2s" if duration<=2 else ">2s"
            bins[key][1]+=1
            coverage[key]+=bool(np.any((r["centers"]>=a)&(r["centers"]<b)))
            vals=[(max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c)),c,d) for c,d in guess]
            iou,c,d=max(vals,default=(0,a,b))
            all_ious.append(iou)
            if iou>=.5:
                bins[key][0]+=1
                errors.append([abs(a-c)/fps,abs(b-d)/fps])
    stats.update(best_iou_mean=float(np.mean(all_ious)) if all_ious else None,
                 durations={k:dict(hits=h,total=n,recall=h/n if n else None,
                                   events_with_center=coverage[k]) for k,(h,n) in bins.items()},
                 boundaries_mae_s=np.mean(errors,axis=0).tolist() if errors else None,boundary_matches=len(errors),
                 normal_videos=len(entirely_normal),normal_videos_alarm=sum(bool(false_per_video[v]) for v in entirely_normal),
                 false_intervals_per_video=dict(false_per_video),score_decode_ms_per_video=seconds*1000/len(false_per_video))
    return stats,scores,guessed


def refinement(centers, coarse_centers, coarse_scores):
    count=max(1,(len(coarse_centers)+3)//4)
    focus=coarse_centers[np.argsort(-coarse_scores,kind="stable")[:count]]
    return np.any(abs(centers[:,None]-focus)<=4,axis=1)


def adaptive_centers(row, model):
    scores=steps(model,row)
    centers=row["centers"]
    coarse=centers%8==4
    selected=coarse|refinement(centers,centers[coarse],scores[coarse])
    return centers[selected],scores[selected]


def adaptive(row, model):
    centers,scores=adaptive_centers(row,model)
    return scores[frame_index(centers,row["frame_count"])]


def include_baselines(scorers,policies,base,bounded,phase3,score_rows):
    lock=json.loads(base.read_bytes())
    other=json.loads(bounded.read_bytes())
    name=other["selected"]
    head=Head(lock,other["heads"][name])
    scorers["frozen"]=lambda r:curve(score_rows[(r["id"],r["category"],r["variant"])],lock["score_source"],lock["adapters"])
    scorers["bounded"]=lambda r:head.predict(score_rows[(r["id"],r["category"],r["variant"])])
    policies.update(frozen=lock["policies"][lock["dev_selected"]],bounded=other["policies"][name])
    previous=json.loads((phase3/"locked.json").read_bytes())
    for n,meta in previous["heads"].items():
        p=phase3/f"{n}.pt"
        if digest(p)!=meta["sha256"]:
            raise ValueError("Phase 3 head hash mismatch")
        m=Matcher(meta["dims"],n).eval()
        m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
        scorers[n]=lambda r,m=m:predict(m,r)
        policies[n]=previous["policies"][n]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--street",type=Path,nargs=4,required=True,metavar=("MANIFEST","TOKENS","FEATURES","SCORES"))
    ap.add_argument("--indoor",type=Path,nargs=4,required=True,metavar=("MANIFEST","TOKENS","FEATURES","SCORES"))
    ap.add_argument("--avenue",type=Path,nargs=5,required=True,metavar=("MANIFEST","STRIDE8","STRIDE4","STRIDE2","SCORES"))
    ap.add_argument("--development-only",action="store_true")
    ap.add_argument("--normal-fit",type=Path,nargs=2,required=True,metavar=("MANIFEST","FEATURES"))
    for k in ("base","bounded","phase3","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    (sm,st,sf,ss),(im,it,inf,ins)=args.street,args.indoor
    street,street_time,identity=rows_for(sm,st,sf)
    indoor,indoor_time,other=rows_for(im,it,inf)
    if other["backbones"]!=identity["backbones"]:
        raise ValueError("Street and indoor backbones differ")
    am,*caches,asc=args.avenue
    all_sources=[]
    nm,nc=args.normal_fit
    for p in (sm,im,am,nm):
        sources={r["source_id"] for r in json.loads(p.read_bytes())["videos"]}
        if any(sources&s for s in all_sources):
            raise ValueError("Media source reused across datasets")
        all_sources.append(sources)
    archive={}
    score_sets=((sm,ss),(im,ins)) if args.development_only else ((sm,ss),(im,ins),(am,asc))
    for m,s in score_sets:
        groups,_,_=read_splits(m,s,required=("holdout",))
        archive.update({(r["id"],r["category"],r["variant"]):r for group in groups.values() for r in group})
    args.out.mkdir(parents=True,exist_ok=False)
    scorers,policies={},{}
    include_baselines(scorers,policies,args.base,args.bounded,args.phase3,archive)
    dev=street["dev"]
    heads={}
    model={}
    for mode in MODES:
        m,history=fit(street["fit"],mode)
        path=args.out/f"{mode}.pt"
        torch.save(m.state_dict(),path)
        model[mode]=m
        heads[mode]=dict(**history,weight_sha256=digest(path))
        scorers[mode]=lambda r,m=m:steps(m,r)[r["index"]]
        policies[mode]=select(dev,[scorers[mode](r) for r in dev],"hysteresis")
        print(json.dumps({"mode":mode,"dev":policies[mode],"loss":history["loss"][-1]}),flush=True)
    regular=max(MODES,key=lambda n:(policies[n]["metrics"]["score"],-policies[n]["metrics"]["false_alarm_queries"]))
    normal,normal_time,normal_meta=rows_for(nm,nc)
    if set(normal)!={"fit"} or any(r["intervals"] for r in normal["fit"]) or normal_meta["backbones"]!=identity["backbones"]:
        raise ValueError("Normal augmentation requires isolated, compatible negative-only sources")
    augmented="augmented"
    m,history=fit(street["fit"]+normal["fit"],regular)
    path=args.out/f"{augmented}.pt"
    torch.save(m.state_dict(),path)
    model[augmented]=m
    heads[augmented]=dict(**history,architecture=regular,weight_sha256=digest(path))
    scorers[augmented]=lambda r,m=m:steps(m,r)[r["index"]]
    policies[augmented]=select(dev,[scorers[augmented](r) for r in dev],"hysteresis")
    candidates=(*MODES,augmented)
    # A candidate that alarms on most absent development queries is ineligible.
    eligible=[n for n in candidates if policies[n]["metrics"]["false_alarm_rate"]<=.5]
    chosen=max(eligible or candidates,key=lambda n:(policies[n]["metrics"]["score"],-policies[n]["metrics"]["false_alarm_queries"]))
    # Keep an absolute confidence floor while discounting elevated video-wide scores.
    relative=f"{chosen}_relative"
    def centered(r, score=scorers[chosen]):
        values=score(r)
        return values-np.maximum(0,np.median(values)-.5)
    scorers[relative]=centered
    policies[relative]=select(dev,[centered(r) for r in dev],"hysteresis")
    for rule in ("threshold","continuous"):
        label=f"{chosen}_{rule}"
        scorers[label]=scorers[chosen]
        policies[label]=select(dev,[scorers[chosen](r) for r in dev],rule)
    config=dict(selected=chosen, max_development_false_alarm_rate=.5,
        development_gate_passed=bool(eligible), seed=SEED,epochs=EPOCHS,heads=heads,
        policies={n:{k:p[k] for k in ("decoder","threshold")} for n,p in policies.items()},
        data_sha256={name:digest(p) for name,p in (("street",sm),("indoor",im),("avenue",am),("normal_fit",nm))},
        feature_identity=identity, code_sha256=digest(Path(__file__)))
    (args.out/"lock.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    if args.development_only:
        print(json.dumps({"selected":chosen,"dev":{n:p["metrics"] for n,p in policies.items() if "metrics" in p}}))
        return
    result={}
    benchmark=[("street",street["holdout"],scorers,policies),("indoor",indoor["holdout"],scorers,policies)]
    timing={}
    m=model[chosen]
    for stride,cache in zip((8,4,2),caches,strict=True):
        groups,timing[str(stride)],meta=rows_for(am,cache)
        if meta["stride"]!=stride or meta["backbones"]!=identity["backbones"]:
            raise ValueError("Avenue cache uses wrong stride or backbone")
        use=dict(scorers) if stride==8 else {chosen:scorers[chosen]}
        if stride==2:
            use["adaptive"]=lambda r:adaptive(r,m)
        which=dict(policies,adaptive=policies[chosen])
        benchmark.append((f"avenue_{stride}",groups["holdout"],use,which))
    for name,rows,methods,thresholds in benchmark:
        result[name]={}
        for lang in VARIANTS:
            group=[r for r in rows if r["variant"]==lang]
            result[name][lang]={}
            for mode,scorer in methods.items():
                if mode=="adaptive":
                    selected=[adaptive_centers(r,m) for r in group]
                    evaluated=[dict(r,centers=c,adaptive_curve=s[frame_index(c,r["frame_count"])])
                               for r,(c,s) in zip(group,selected,strict=True)]
                    value,scores,guesses=assess(evaluated,lambda r:r["adaptive_curve"],thresholds[mode])
                else:
                    evaluated=group
                    value,scores,guesses=assess(group,scorer,thresholds[mode])
                result[name][lang][mode]=value
                out=args.out/f"{name}-{lang}-{mode}"
                out.mkdir()
                public=[{k:v for k,v in r.items() if k not in ("cross","features","adaptive_curve")} for r in evaluated]
                save_predictions(out,public,scores,guesses)
        print(json.dumps({"split":name,"en":{k:v["score"] for k,v in result[name]["en"].items()},
                               "zh":{k:v["score"] for k,v in result[name]["zh"].items()}}),flush=True)
    report=dict(results=result,development={k:p["metrics"] for k,p in policies.items() if "metrics" in p},
                avenue_extraction=timing,token_extraction=dict(street=street_time,indoor=indoor_time,normal_fit=normal_time),
                peak_train_rss_mib=peak_rss_mib())
    (args.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
