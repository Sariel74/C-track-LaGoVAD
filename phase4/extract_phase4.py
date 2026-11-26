"""Cache SigLIP 2 tokens and dense X-CLIP contexts without changing either backbone."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor

from extract_features import Encoder, NORMAL, identity, peak_rss_mib
from extract_scores import VARIANTS, digest, read_frames


class TokenEncoder:
    def __init__(self, siglip):
        self.processor=AutoProcessor.from_pretrained(siglip,local_files_only=True)
        self.model=AutoModel.from_pretrained(siglip,local_files_only=True,use_safetensors=True).eval()

    @torch.inference_mode()
    def __call__(self, queries):
        text=self.processor(text=[s.lower() for s in queries],padding="max_length",max_length=64,
                            truncation=True,return_tensors="pt")
        result=self.model.text_model(**text).last_hidden_state
        mask=text["input_ids"].ne(self.processor.tokenizer.pad_token_id)
        if result.shape[:2]!=mask.shape or not mask.any(1).all() or not torch.isfinite(result).all():
            raise ValueError("Unexpected SigLIP 2 token output")
        return F.normalize(result.float(),dim=-1).numpy(),mask.numpy()


def prompts(video):
    variants=VARIANTS if video["split"]=="holdout" else ("en",)
    keys=[(q["category"],l) for q in video["queries"] for l in variants]
    queries=[q["text"][l] for q in video["queries"] for l in variants]
    return keys,[*queries,*NORMAL.values()]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","xclip","siglip","output"):
        ap.add_argument(k,type=Path)
    ap.add_argument("--stride",type=int,choices=(2,4,8))
    ap.add_argument("--threads",type=int,default=8)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    raw=args.manifest.read_bytes()
    provenance=dict(backbones=identity(args.xclip,args.siglip), manifest_sha256=sha256(raw).hexdigest(),
                    stride=args.stride, extractor_sha256=digest(Path(__file__)),threads=args.threads)
    args.output.mkdir(parents=True,exist_ok=True)
    metadata=args.output/"settings.json"
    if metadata.exists() and json.loads(metadata.read_bytes())!=provenance:
        raise ValueError("Choose a new cache directory for changed settings")
    metadata.write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    tokens=TokenEncoder(args.siglip)
    encoder=Encoder(args.xclip,args.siglip,torch.device("cpu")) if args.stride else None
    for row in json.loads(raw)["videos"]:
        target=args.output/f"{row['id']}.npz"
        if target.exists():
            continue
        start=perf_counter()
        keys,queries=prompts(row)
        hidden,mask=tokens(queries)
        arrays=dict(tokens=hidden,token_mask=mask,query_keys=keys)
        timings={}
        if encoder is not None:
            path=args.root/row["file"]
            if digest(path)!=row["sha256"]:
                raise ValueError(f"Video SHA mismatch for {row['id']}")
            frames=read_frames(path,row["frame_count"],row["fps"])
            centers=np.arange(4%args.stride,len(frames),args.stride)
            if args.stride<8:
                centers=centers[centers>=4]
            features,timings=encoder.encode(frames,centers,queries)
            arrays.update(features,centers=centers)
        info=dict(id=row["id"],centers=len(arrays.get("centers",[])),seconds=perf_counter()-start,
                  peak_rss_mib=peak_rss_mib(),token_shape=list(hidden.shape),**timings)
        temp=target.with_suffix(".partial.npz")
        np.savez_compressed(temp,**arrays,timing=json.dumps(info))
        temp.replace(target)
        print(json.dumps(info),flush=True)


if __name__=="__main__":
    main()
