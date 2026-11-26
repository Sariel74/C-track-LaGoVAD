"""Run a locked cross-attention candidate on one local video."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch

from competition_metrics import decoder, frame_index
from extract_features import Encoder, NORMAL, identity, peak_rss_mib
from extract_phase4 import TokenEncoder
from extract_scores import digest
from train_phase4 import Cross, RULES, refinement, steps


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("video","xclip","siglip","lock","weights","output"):
        ap.add_argument(k,type=Path)
    ap.add_argument("--query",required=True)
    ap.add_argument("--lang",choices=("en","zh"),required=True)
    ap.add_argument("--mode",choices=("cross","margin","mine","augmented"))
    ap.add_argument("--stride",choices=(2,4,8),type=int,default=8)
    ap.add_argument("--adaptive",action="store_true",help="Scan every 8 frames, refine selected windows at stride 2")
    ap.add_argument("--threads",type=int,default=8)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg=json.loads(args.lock.read_bytes())
    mode=args.mode or cfg["selected"]
    if digest(args.weights)!=cfg["heads"][mode]["weight_sha256"]:
        raise ValueError("Checkpoint hash differs from locked head")
    expected=cfg["feature_identity"]["backbones"]
    if expected!=identity(args.xclip,args.siglip):
        raise ValueError("Backbone, preprocessing, or environment differs from locked head")
    encoder=Encoder(args.xclip,args.siglip,torch.device("cpu"))
    tokens=TokenEncoder(args.siglip)
    model=Cross(cfg["heads"][mode].get("architecture",mode)!="cross").eval()
    model.load_state_dict(torch.load(args.weights,weights_only=True,map_location="cpu"))
    start=perf_counter()
    with av.open(str(args.video)) as container:
        video=container.streams.video[0]
        video.thread_type="AUTO"
        frames,timestamps=[],[]
        for frame in container.decode(video):
            frames.append(frame.to_ndarray(format="rgb24"))
            timestamps.append(float(frame.time))
    if len(frames)<5 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps)<=0):
        raise ValueError("Expected at least five decoded frames with increasing timestamps")
    centers=np.arange(4,len(frames),8 if args.adaptive else args.stride)
    queries=[args.query,NORMAL[args.lang]]
    hidden,valid=tokens(queries)
    def score_at(indices):
        features,_=encoder.encode(frames,indices,queries)
        arrays=(features["xframes"],hidden[0],valid[0],hidden[1],valid[1])
        return steps(model,{"cross":tuple(torch.from_numpy(x) for x in arrays)})

    compact=score_at(centers)
    if args.adaptive:
        fine=np.arange(4,len(frames),2)
        fine=fine[fine%8!=4]
        fine=fine[refinement(fine,centers,compact)]
        if len(fine):
            new_scores=score_at(fine)
            order=np.argsort(np.r_[centers,fine])
            centers=np.r_[centers,fine][order]
            compact=np.r_[compact,new_scores][order]
    scores=compact[frame_index(centers,len(frames))]
    policy=cfg["policies"][mode]
    spans=decoder(scores,policy["threshold"],*RULES[policy["decoder"]])
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"scores.csv").open("w",newline="",encoding="utf-8") as stream:
        w=csv.writer(stream)
        w.writerow(("frame","seconds","score"))
        w.writerows(zip(range(len(frames)),timestamps,scores,strict=True))
    result=dict(mode=mode,stride=8 if args.adaptive else args.stride,adaptive=args.adaptive,centers=len(centers),
                intervals=spans,frames=len(frames),seconds=perf_counter()-start,
                peak_rss_mib=peak_rss_mib(),sha256=digest(args.weights))
    (args.output/"prediction.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
