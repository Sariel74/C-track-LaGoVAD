"""Single-video C-track inference with optional event proposal heads."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import av
import numpy as np
import torch

from extract_scores import Scorer, digest
from fusion import COMBINATIONS, curves, decisions, fuse, native
from query_experiment import normalize, variants
from translate_ablation import translate

OPTIMIZED=("rerank","weighted","cascade")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("video","xclip","siglip","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--query",required=True)
    p.add_argument("--category",help="User-supplied competition category; defaults to the query")
    p.add_argument("--mode",choices=("raw","direct","normalized","dual"),default="raw")
    p.add_argument("--translator",type=Path)
    p.add_argument("--strategy",choices=("frozen",*COMBINATIONS,*OPTIMIZED),default="frozen")
    p.add_argument("--clip-b32",type=Path)
    p.add_argument("--qd",type=Path)
    p.add_argument("--uni",type=Path)
    p.add_argument("--uni-config",type=Path)
    p.add_argument("--threads",type=int,default=8)
    a=p.parse_args()
    query=a.query.strip()
    if not query or a.threads<1:
        p.error("Provide a nonempty query and positive thread count")
    if a.mode!="raw" and not a.translator:
        p.error("Translated modes need --translator")
    supplied={n:getattr(a,n) for n in ("qd","uni") if getattr(a,n)}
    needed=set(COMBINATIONS[a.strategy][1]) if a.strategy in COMBINATIONS else set()
    if a.strategy in ("rerank","cascade"):
        needed={"qd","uni"}
    if needed-set(supplied) or (supplied and not a.clip_b32) or ("uni" in supplied and not a.uni_config):
        p.error("Provide the selected proposal weights, shared --clip-b32 and --uni-config for UniVTG")
    if a.output.exists():
        p.error("Choose a fresh output directory")
    root=Path(__file__).resolve().parents[1]
    lock=json.loads((root/"phase5/evidence/lock.json").read_bytes())
    final=json.loads((Path(__file__).with_name("evidence")/"lock.json").read_bytes())
    hashes=json.loads((root/"phase6/evidence/model_manifest.json").read_bytes())
    for key,path in (("xclip",a.xclip),("siglip2",a.siglip)):
        if digest(path/"model.safetensors")!=lock["cache"][key]:
            raise ValueError(f"Unexpected {key} weights")
    for key,path in (("clip_b16",root/"clip16/pytorch_model.bin"),("lagovad",root/"upstream/ckpts/best.ckpt"),
                     *supplied.items()):
        if digest(path)!=hashes[key]["sha256"]:
            raise ValueError(f"Unexpected {key} weights")
    if "uni" in supplied and digest(a.uni_config)!=hashes["uni"]["config_sha256"]:
        raise ValueError("Unexpected UniVTG configuration")

    torch.set_num_threads(a.threads)
    torch.manual_seed(7)
    start=perf_counter()
    prompts=[query]
    if a.mode!="raw":
        tx=translate(a.translator,list(dict.fromkeys((query,normalize(query)))))
        prompts=variants([query],tx)[query][a.mode]
    with av.open(str(a.video)) as container:
        stream=container.streams.video[0]
        stream.thread_type="AUTO"
        fps=float(stream.average_rate or 0)
        frames,times=[],[]
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            times.append(float(frame.time))
    if len(frames)<5 or fps<=0 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError("Need five or more frames with finite monotonic timestamps")
    times=np.array(times)-times[0]
    edges=np.r_[times,times[-1]+np.median(np.diff(times))]
    centers=np.arange(4,len(frames),8)
    scorer=Scorer(torch.device("cpu"),a.xclip,a.siglip)
    if a.strategy in OPTIMIZED:
        from optimize import NORMAL, run_live
        combined,timing=scorer.run(frames,centers,[*prompts,*NORMAL])
        features,normal=combined[:len(prompts)],combined[len(prompts):]
    else:
        features,timing=scorer.run(frames,centers,prompts)
    del scorer
    row=dict(fps=fps,base=curves(features,centers,len(frames),lock),native={})
    proposals={}
    grounding_times={}
    if supplied:
        from ground import run
        video=a.video.resolve()
        manifest=dict(videos=[dict(id="input",split="holdout",source_id="input",file=video.name,
            sha256=digest(video),frame_count=len(frames),fps=fps,
            queries=[dict(category="query",intervals=[],text=dict(en=prompts[0],zh=prompts[-1]))])])
        with TemporaryDirectory() as directory:
            directory=Path(directory)
            manifest_path=directory/"manifest.json"
            manifest_path.write_text(json.dumps(manifest),encoding="utf-8")
            for name,weights in supplied.items():
                t=perf_counter()
                path=directory/f"{name}.json"
                run(SimpleNamespace(model=name,clip=a.clip_b32,checkpoint=weights,config=a.uni_config if name=="uni" else None,
                                    data=[(video.parent,manifest_path)],output=path))
                packet=json.loads(path.read_bytes())["videos"]["input"]
                channels=[native(packet,"query/en")]
                if len(prompts)==2:
                    channels.append(native(packet,"query/zh"))
                row["native"][name]=(np.mean([x[0] for x in channels],axis=0),
                                     np.concatenate([x[1] for x in channels]),np.concatenate([x[2] for x in channels]))
                _,conf,windows=row["native"][name]
                proposals[name]=[dict(frames=[int(i),int(j)],confidence=float(c)) for (i,j),c in zip(windows,conf,strict=True) if j>i]
                grounding_times[name]=perf_counter()-t
    outputs=decisions(row,final["policies"],final["native_thresholds"])
    extra={}
    if a.strategy in OPTIMIZED:
        opt=json.loads((root/"optimization/evidence/lock.json").read_bytes())
        selected,ranking,margin=run_live(features,normal,centers,len(frames),lock,fps,row["native"],opt,a.strategy)
        extra={"optimized_ranking":ranking,"query_minus_normal":margin}
    else:
        selected=outputs["frozen"] if a.strategy=="frozen" else fuse(row,a.strategy,final["policies"],final["combinations"][a.strategy])

    def timestamp(entry):
        left,right=entry["frames"]
        return dict(entry,start_seconds=float(edges[left]),end_seconds=float(edges[right]))

    result=dict(query=query,category=a.category or query,category_source="user" if a.category else "query",
                found=bool(selected),mode=a.mode,strategy=a.strategy,
                prompts=prompts,fps=fps,frames=len(frames),events=[timestamp(e) for e in selected],
                models={n:{"found":bool(values),"events":[timestamp(e) for e in values],
                            **({"raw_proposals":[timestamp(e) for e in proposals[n]]} if n in proposals else {})}
                        for n,values in outputs.items()},
                elapsed_seconds=perf_counter()-start,model_seconds=timing,grounding_seconds=grounding_times)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"result.json").write_bytes((json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    with (a.output/"scores.csv").open("w",encoding="utf-8",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(("frame","seconds","frozen","lagovad","anomaly_prior",*row["native"],*extra))
        out.writerows(zip(range(len(frames)),times,row["base"]["frozen"],row["base"]["lagovad"],row["base"]["prior"],
                          *(x[0] for x in row["native"].values()),*extra.values(),strict=True))


if __name__=="__main__":
    main()
