"""Check trained heads with reviewed natural-language prompts on unchanged video features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from extract_features import NORMAL
from extract_phase4 import TokenEncoder
from extract_scores import digest
from probe import query_table
from train_phase4 import Cross, steps
from competition_metrics import frame_index


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","siglip","phase4","output"):
        ap.add_argument(k,type=Path)
    a=ap.parse_args()
    torch.set_num_threads(4)
    p4=json.loads((a.phase4/"locked-eval/lock.json").read_bytes())
    heads={}
    for name in ("cross","margin"):
        m=Cross(name!="cross").eval()
        file=a.phase4/"locked-eval"/f"{name}.pt"
        assert digest(file)==p4["heads"][name]["weight_sha256"]
        m.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
        heads[name]=m
    enc=TokenEncoder(a.siglip)
    assert digest(a.siglip/"model.safetensors")==p4["feature_identity"]["backbones"]["siglip2"]
    output={}
    for v in json.loads(a.manifest.read_bytes())["videos"]:
        id=v["id"]
        keys,terms=zip(*query_table(v).items(),strict=True)
        terms=[*terms,*NORMAL.values()]
        tokens,valid=enc(terms)
        with np.load(a.phase4/"avenue-8"/f"{id}.npz",allow_pickle=False) as archive:
            frames=archive["xframes"]
            ix=frame_index(archive["centers"],v["frame_count"])
        result={}
        for i,k in enumerate(keys):
            normal=-2 if k.endswith("-en") else -1
            arrays=(frames,tokens[i],valid[i],tokens[normal],valid[normal])
            result[k]={n:steps(m,{"cross":tuple(torch.from_numpy(x) for x in arrays)})[ix].tolist() for n,m in heads.items()}
        output[id]=result
    a.output.write_text(json.dumps(output,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
