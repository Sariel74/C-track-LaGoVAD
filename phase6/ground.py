"""Run official temporal localization heads on shared CLIP B/32 features."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import clip
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from competition_metrics import frame_index
from extract_features import peak_rss_mib
from extract_scores import digest, read_frames

CLIP_SHA="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
MD5={"qd":"909ab9d5002e2812298b71b099b1068d","eatr":"a99cbd9a66d33ade2c7fd58c35ef0c5b"}


def load_head(name,path,cfg):
    if name in MD5:
        with path.open("rb") as f:
            if hashlib.file_digest(f,"md5").hexdigest()!=MD5[name]:
                raise ValueError("Publisher checksum mismatch")
    if name=="uni":
        from model.univtg import build_model
        args=SimpleNamespace(**json.loads(cfg.read_bytes()))
        args.v_feat_dim+=2
    elif name=="qd":
        from lighthouse.common.qd_detr import build_model
    else:
        from lighthouse.common.eatr import build_model
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint=torch.load(path,map_location="cpu",weights_only=name=="uni")
    if name!="uni":
        args=checkpoint["opt"]
    args.device="cpu"
    m,_=build_model(args)
    state={k.removeprefix("module."):v for k,v in checkpoint["model"].items()}
    m.load_state_dict(state,strict=True)
    return m.eval(),float(args.clip_length)


@torch.inference_mode()
def run(a):
    torch.manual_seed(7)
    torch.set_num_threads(6)
    if digest(a.clip)!=CLIP_SHA:
        raise ValueError("Unexpected OpenAI CLIP checkpoint")
    m,seconds=load_head(a.model,a.checkpoint,a.config)
    c,prep=clip.load(str(a.clip),device="cpu",jit=False)
    output={}
    for root,manifest in a.data:
        for v in json.loads(manifest.read_bytes())["videos"]:
            if v["split"]=="fit":
                continue
            t=perf_counter()
            file=root/v["file"]
            if digest(file)!=v["sha256"]:
                raise ValueError(f'Input media changed: {v["id"]}')
            frames=read_frames(file,v["frame_count"],v["fps"])
            size=round(seconds*v["fps"])
            start=np.arange(0,len(frames),size)
            centers=np.minimum(start+size//2,len(frames)-1)
            features=normalize(c.encode_image(torch.stack([prep(Image.fromarray(frames[i])) for i in start])).float())
            edges=torch.arange(len(start)+1,dtype=torch.float32)/len(start)
            tef=torch.stack([edges[:-1],edges[1:]],dim=1)
            video=torch.cat([features,tef],dim=-1)[None]
            shared=perf_counter()-t
            items={}
            for q in v["queries"]:
                for lang in (("en","zh") if v["split"]=="holdout" else ("en",)):
                    t=perf_counter()
                    ids=clip.tokenize(q["text"][lang],truncate=True)
                    text=c.token_embedding(ids)+c.positional_embedding
                    text=c.ln_final(c.transformer(text.permute(1,0,2)).permute(1,0,2))
                    valid=ids.ne(0)
                    args=dict(src_txt=text,src_txt_mask=valid.float(),src_vid=video,
                              src_vid_mask=torch.ones(1,len(start)))
                    if a.model=="uni":
                        # UniVTG dataset loads L2-normalized, unpadded token features.
                        args.update(src_txt=normalize(text[:,valid[0]],dim=-1),
                                    src_txt_mask=torch.ones(1,int(valid.sum())))
                        z=m(**args)
                        anchors=((torch.arange(len(start))+seconds/2)/len(start))[:,None]
                        boxes=(z["pred_spans"][0]+anchors)*(len(frames)/v["fps"])
                        conf=z["pred_logits"][0,:,0]
                    else:
                        from lighthouse.common.utils.span_utils import span_cxw_to_xx
                        z=m(**args,src_aud=None)
                        boxes=span_cxw_to_xx(z["pred_spans"][0])*len(start)*seconds
                        conf=z["pred_logits"][0].softmax(-1)[:,0]
                    sal=z["saliency_scores"][0].numpy()
                    if len(sal)!=len(start) or any(not torch.isfinite(x).all() for x in (boxes,conf,z["saliency_scores"])):
                        raise ValueError("Invalid model output")
                    raw=boxes.clamp(0,len(frames)/v["fps"]).tolist()
                    items[q["category"]+"/"+lang]=dict(gt=q["intervals"],windows_seconds=raw,
                        confidence=conf.tolist(),saliency=sal.tolist(),query_seconds=perf_counter()-t)
            output[v["id"]]=dict(split=v["split"],source=v["source_id"],file_sha256=v["sha256"],
                fps=v["fps"],frames=len(frames),centers=centers.tolist(),starts=start.tolist(),
                initial_seconds=shared,peak_rss_mib=peak_rss_mib(),queries=items)
            print(json.dumps(dict(id=v["id"],queries=len(items),first_window=next(iter(items.values()))["windows_seconds"][0])),flush=True)
    a.output.write_bytes((json.dumps(dict(model=a.model,sha256=digest(a.checkpoint),clip_sha256=CLIP_SHA,
                         config_sha256=digest(a.config) if a.config else None,
                         clip_seconds=seconds,videos=output),allow_nan=False)+"\n").encode())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("clip","checkpoint","output"):
        p.add_argument(n,type=Path)
    p.add_argument("--model",choices=("uni","qd","eatr"),required=True)
    p.add_argument("--config",type=Path)
    p.add_argument("--data",type=Path,nargs=2,action="append",required=True)
    run(p.parse_args())


if __name__=="__main__":
    main()
