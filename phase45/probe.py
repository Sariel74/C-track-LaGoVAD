"""Replay short-event queries on local Avenue videos and test window span."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import torch

from avenue_baseline import frame_labels, indexed_files
from competition_metrics import spans
from extract_scores import GENERIC_QUERY, WINDOW, STREAMS, Scorer, digest
from extract_features import peak_rss_mib

NORMAL = {"en":"People walk normally along a campus walkway.", "zh":"行人在校园通道上正常行走。"}
GENERIC = {"en":"An unusual action occurs in the scene.", "zh":"画面中发生了异常行为。"}
EVENTS = {
    "avenue-test-11":[
        (12,34, "A person bends down to reach a dark bag.", "A person puts a dark bag down and straightens up.", "有人弯腰伸手去拿深色包。", "有人放下深色包后直起身。"),
        (112,125, "A dark bag drops to the pavement near a standing person.", "A standing person lifts a dark bag off the pavement.", "站着的人旁边有一个深色包掉到地面。", "站着的人把深色包从地上提起来。"),
        (143,164, "A person bends down to pick up a dark bag.", "A person bends down to put a dark bag on the ground.", "有人弯腰捡起深色包。", "有人弯腰把深色包放到地上。")],
    "avenue-test-14":[
        (398,410, "A person throws white sheets upward.", "A person gathers white sheets from the ground.", "有人把白纸抛向空中。", "有人从地面捡起白纸。"),
        (484,507, "A person bends or crouches to gather white sheets.", "A person stands upright and throws white sheets upward.", "有人弯腰或蹲下去捡白纸。", "有人站着把白纸抛向空中。")],
    "avenue-test-13":[
        (457,466, "A person raises and tosses white sheets into the air.", "A person crouches to gather white sheets from the pavement.", "有人举起白纸并将纸抛向空中。", "有人蹲下从地面捡起白纸。")],
}


def query_table(row):
    prompts=[]
    for lang in ("en","zh"):
        prompts.extend([(f"generic-{lang}",GENERIC[lang]),(f"normal-{lang}",NORMAL[lang])])
    for a,b,c,w,cz,wz in EVENTS.get(row["id"],[]):
        prompts.extend([(f"{a}-target-en",c),(f"{a}-wrong-en",w),(f"{a}-target-zh",cz),(f"{a}-wrong-zh",wz)])
    return dict(prompts)


@torch.inference_mode()
def short_window(scorer, frames, centers, queries):
    # One planned contrast: preserve center, count, weights and full X-CLIP forward.
    offsets=np.arange(-3,5)
    tokens=scorer.xclip_proc(text=queries,padding=True,truncation=True,max_length=77,return_tensors="pt")
    windows=np.clip(centers[:,None]+offsets,0,len(frames)-1)
    result=[]
    for group in np.array_split(windows,(len(windows)+1)//2):
        pixels=scorer.xclip_proc.image_processor(
            [[frames[k] for k in window] for window in group],return_tensors="pt")["pixel_values"]
        result.append(scorer.xclip(pixel_values=pixels,**tokens).logits_per_video.float().cpu().numpy())
    return np.concatenate(result).T


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("root","manifest","xclip","siglip","output"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    torch.set_num_threads(8)
    vids=json.loads(args.manifest.read_bytes())["videos"]
    labels=indexed_files(args.root,"*_label.mat","_label.mat",21)
    scorer=Scorer(torch.device("cpu"),args.xclip,args.siglip)
    args.output.mkdir(parents=True,exist_ok=True)
    for row in vids:
        target=args.output/f'{row["id"]}.json'
        if target.exists():
            continue
        path=args.root/row["file"]
        if digest(path)!=row["sha256"]:
            raise ValueError("Video hash mismatch")
        times,frames=[],[]
        with av.open(str(path)) as container:
            stream=container.streams.video[0]
            stream.thread_type="AUTO"
            fps=float(stream.average_rate)
            for frame in container.decode(stream):
                times.append(float(frame.time))
                frames.append(frame.to_ndarray(format="rgb24"))
        if fps!=row["fps"] or len(frames)!=row["frame_count"] or not np.isfinite(times).all():
            raise ValueError("Video metadata differs")
        pts_error=float(np.max(abs(np.array(times)-times[0]-np.arange(len(times))/fps)))
        if pts_error>1e-6:
            raise ValueError("Unexpected nonuniform PTS")
        if row["annotation_sha256"]:
            annotation=labels[int(row["id"].split("-")[-1])]
            y=frame_labels(annotation)
            if digest(annotation)!=row["annotation_sha256"] or len(y)!=len(frames) or spans(y)!=row["queries"][0]["intervals"]:
                raise ValueError("Frame mask differs")
        event_spans=[(a,b) for a,b in row["queries"][0]["intervals"] if b-a<=fps]
        if [tuple(e[:2]) for e in EVENTS.get(row["id"],[])]!=event_spans:
            raise ValueError("Event reviewed text does not map to manifest")
        centers=np.arange(4,len(frames),8)
        prompts=query_table(row)
        values,times_model=scorer.run(frames,centers,list(prompts.values()))
        compact=short_window(scorer,frames,centers,list(prompts.values()))
        result=dict(id=row["id"],fps=fps,frames=len(frames),pts_start=times[0],pts_error=pts_error,
                    centers=centers.tolist(),terms=prompts,streams=STREAMS,original_window=WINDOW.tolist(),
                    generic_prior_text=GENERIC_QUERY,short_window=list(range(-3,5)),scores=values.tolist(),
                    xclip_short=compact.tolist(),model_seconds=times_model,peak_rss_mib=peak_rss_mib(),
                    input_sha256=row["sha256"],annotation_sha256=row["annotation_sha256"])
        target.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if k not in ("terms","centers","scores","xclip_short")}),flush=True)


if __name__=="__main__":
    main()
