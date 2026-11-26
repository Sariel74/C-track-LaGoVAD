"""Cache two context-aware normal-reference prompts on the locked media."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from extract_scores import Scorer, digest, read_frames
from optimize import NORMAL


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("repo","street","indoor","xclip","siglip","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    torch.set_num_threads(8)
    scorer=Scorer(torch.device("cpu"),a.xclip,a.siglip)
    a.output.mkdir(parents=True,exist_ok=False)
    for root,manifest in ((a.street,"reports/evidence/phase2-complex-manifest.json"),
                          (a.indoor,"reports/evidence/phase3-final-manifest.json"),
                          (a.repo/"data_external/avenue","phase4/evidence/avenue.json")):
        for row in json.loads((a.repo/manifest).read_bytes())["videos"]:
            if row["split"]=="fit":
                continue
            t=perf_counter()
            video=root/row["file"]
            if digest(video)!=row["sha256"]:
                raise ValueError("Media checksum mismatch")
            frames=read_frames(video,row["frame_count"],row["fps"])
            centers=np.arange(4,len(frames),8)
            scores,times=scorer.run(frames,centers,list(NORMAL))
            info=dict(id=row["id"],sha256=row["sha256"],centers=centers.tolist(),
                      scores=scores.tolist(),seconds=perf_counter()-t,timing=times)
            (a.output/f'{row["id"]}.json').write_bytes(json.dumps(info,allow_nan=False).encode())
            print(json.dumps({k:info[k] for k in ("id","seconds","timing")}),flush=True)


if __name__=="__main__":
    main()
