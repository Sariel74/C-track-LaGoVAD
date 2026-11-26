"""Search a local video and emit frame scores and timestamped matching intervals."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch

from extract_scores import Scorer, digest
from query_experiment import MODES, normalize, variants
from system import MODELS, predict, scores
from translate_ablation import translate


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("video","lock","xclip","siglip","output"):
        ap.add_argument(n,type=Path)
    ap.add_argument("--query",required=True)
    ap.add_argument("--mode",choices=MODES,default="raw")
    ap.add_argument("--translator",type=Path)
    ap.add_argument("--model",choices=MODELS,default="frozen")
    ap.add_argument("--threads",type=int,default=8)
    a=ap.parse_args()
    query=a.query.strip()
    if not query or a.threads<1:
        ap.error("Provide a nonempty query and positive thread count")
    if a.mode!="raw" and a.translator is None:
        ap.error("--translator is required for translated modes")
    torch.set_num_threads(a.threads)
    started=perf_counter()
    lock=json.loads(a.lock.read_bytes())
    for name,path in (("xclip",a.xclip),("siglip2",a.siglip)):
        if digest(path/"model.safetensors")!=lock["cache"][name]:
            raise ValueError(f"Unexpected {name} checkpoint")
    prompts=[query]
    if a.mode!="raw":
        tx=translate(a.translator,list(dict.fromkeys((query,normalize(query)))))
        prompts=list(dict.fromkeys(variants([query],tx)[query][a.mode]))
    with av.open(str(a.video)) as c:
        st=c.streams.video[0]
        st.thread_type="AUTO"
        if not st.average_rate:
            raise ValueError("Missing video FPS")
        fps=float(st.average_rate)
        frames,times=[],[]
        for f in c.decode(st):
            frames.append(f.to_ndarray(format="rgb24"))
            times.append(float(f.time))
    if len(times)<5 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError("Expected at least five frames with increasing finite timestamps")
    times=np.array(times)-times[0]
    edge=np.r_[times,times[-1]+np.median(np.diff(times))]
    centers=np.arange(4,len(frames),8)
    scorer=Scorer(torch.device("cpu"),a.xclip,a.siglip)
    matrix,cost=scorer.run(frames,centers,prompts)
    values=scores(matrix,centers,len(frames),lock,a.model)
    intervals=predict(values,lock["phase5_policies"][a.model])
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/"scores.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(("frame","seconds","score"))
        w.writerows(zip(range(len(frames)),times,values,strict=True))
    report=dict(model=a.model,mode=a.mode,query=query,prompts=prompts,frames=len(frames),fps=fps,device="cpu",
                elapsed_seconds=perf_counter()-started,model_seconds=cost,peak_gpu_mib=None,
                matched=bool(intervals),intervals=[dict(frames=[i,j],seconds=[float(edge[i]),float(edge[j])],
                                                       score=float(values[i:j].max())) for i,j in intervals])
    (a.output/"result.json").write_bytes((json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    main()
