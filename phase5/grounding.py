"""Run official Lighthouse heads with local CLIP and PyAV on the same labeled clips."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import hashlib

import numpy as np
import torch
from torch.nn import functional as F
import clip

from lighthouse.common.moment_detr import build_model as moment
from lighthouse.common.qd_detr import build_model as qd
from lighthouse.common.utils.span_utils import span_cxw_to_xx

from extract_scores import digest, read_frames

WEIGHTS={"moment": "84adb54a1801f7f2964e3bb5a6e23eaf","qd":"909ab9d5002e2812298b71b099b1068d"}
CLIP_SHA="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("media","manifest","clip","weights","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model", choices=tuple(WEIGHTS),required=True)
    args=parser.parse_args()
    torch.set_num_threads(6)
    with args.weights.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=WEIGHTS[args.model] or digest(args.clip)!=CLIP_SHA:
            raise ValueError("Model weights differ from publisher")
    model_clip,prep=clip.load(str(args.clip),device="cpu",jit=False)
    checkpoint=torch.load(args.weights,map_location="cpu",weights_only=False)
    config=checkpoint["opt"]
    config.device="cpu"
    model,_={"moment":moment,"qd":qd}[args.model](config)
    model.load_state_dict(checkpoint["model"],strict=True)
    model.eval()
    rows=[]
    details={}
    for video in json.loads(args.manifest.read_bytes())["videos"]:
        started=perf_counter()
        path=args.media/video["file"]
        if digest(path)!=video["sha256"]:
            raise ValueError("Media hash mismatch")
        frames=read_frames(path,video["frame_count"],video["fps"])
        from PIL import Image
        step=config.clip_length
        indices=np.arange(0,len(frames),round(video["fps"]*step))
        images=torch.stack([prep(Image.fromarray(frames[i])) for i in indices])
        visual=F.normalize(model_clip.encode_image(images).float(),dim=-1)
        edges=torch.arange(len(indices)+1).float()/len(indices)
        visual=torch.cat([visual,torch.stack((edges[:-1],edges[1:]),dim=-1)],dim=-1)[None]
        prompts=video["queries"][0]["text"]
        for lang in ("en","zh"):
            token=clip.tokenize(prompts[lang],truncate=True)
            txt=model_clip.token_embedding(token)+model_clip.positional_embedding
            txt=model_clip.ln_final(model_clip.transformer(txt.permute(1,0,2)).permute(1,0,2))
            out=model(src_vid=visual,src_vid_mask=torch.ones(1,len(indices)),src_txt=txt,
                      src_txt_mask=(token!=0).float(),src_aud=None)
            confidence=out["pred_logits"][0].softmax(-1)[:,0]
            boxes=span_cxw_to_xx(out["pred_spans"][0])*len(indices)*step
            score=out["saliency_scores"][0].numpy()[np.minimum(np.arange(len(frames))//round(video["fps"]*step),len(indices)-1)]
            best=int(confidence.argmax())
            key=f'{video["id"]}-{lang}'
            details[key]=dict(top_window_seconds=boxes[best].clamp(0,len(frames)/video["fps"]).tolist(),
                              confidence=float(confidence[best]),elapsed_seconds=perf_counter()-started,frame_scores=score.tolist())
            rows.append(dict(id=video["id"],frame_count=len(frames),fps=video["fps"],centers=indices,
                             intervals=video["queries"][0]["intervals"],lang=lang,
                             key=key))
    from competition_metrics import evaluate
    metrics={}
    for lang in ("en","zh"):
        subset=[r for r in rows if r["lang"]==lang]
        ranked=[]
        guesses=[]
        for r in subset:
            v=details[r["key"]]
            ranked.append(np.array(v["frame_scores"]))
            left,right=[round(i*r["fps"]) for i in v["top_window_seconds"]]
            guesses.append([[left,right]] if right>left else [])
        metrics[lang]=evaluate(subset,ranked,guesses)
    args.output.write_text(json.dumps(dict(checkpoint_sha256=digest(args.weights),clip_seconds=step,
        policy="unconditional top-1, diagnostic only",metrics=metrics,details=details),indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
