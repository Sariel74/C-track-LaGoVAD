"""Render a local frame-score plot and optional overlay video for a selected public clip."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import ImageDraw

from competition_metrics import mask


def plot_scores(curve, row, fps, file):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    t = np.arange(len(curve)) / fps
    figure, panel = plt.subplots(figsize=(8, 3.2),layout="constrained")
    panel.plot(t, curve,color="#175c99",linewidth=1.7,label="Query score")
    for label, intervals, color in (("Ground truth", row["intervals"], "#47ae79"),
                                    ("Prediction", row["predicted"], "#e89b53")):
        for i,(a,b) in enumerate(intervals):
            panel.axvspan(a/fps,b/fps,color=color,alpha=0.24,label=label if i==0 else None)
    panel.set(xlabel="Time (seconds)",ylabel="Frame score",title=f"{row['id']} · {row['category']}")
    panel.legend(loc="upper right")
    figure.savefig(file,dpi=150)
    plt.close(figure)


def make_overlay(source, curve, row, file):
    actual=mask(len(curve),row["intervals"])
    predicted=mask(len(curve),row["predicted"])
    with av.open(str(source)) as inp, av.open(str(file),"w") as output:
        src=inp.streams.video[0]
        rate=src.average_rate
        target=output.add_stream("libx264",rate=rate,options={"preset":"veryfast","crf":"20"})
        target.width,target.height,target.pix_fmt=src.width,src.height,"yuv420p"
        n=0
        for n,frame in enumerate(inp.decode(src),start=1):
            im=frame.to_image()
            draw=ImageDraw.Draw(im)
            draw.rectangle((0,0,im.width,34),fill=(18,20,28))
            draw.text((9,9),f"{row['category']}   frame {n-1}   score {curve[n-1]:.3f}   GT {int(actual[n-1])}   pred {int(predicted[n-1])}",
                      fill=(239,242,246))
            result=av.VideoFrame.from_image(im)
            result.pts,result.time_base=n-1,1/rate
            output.mux(target.encode(result))
        output.mux(target.encode())
    if n != len(curve):
        raise ValueError("Overlay video length differs from scores")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("scores",type=Path)
    parser.add_argument("video",type=Path)
    parser.add_argument("category")
    parser.add_argument("output",type=Path)
    parser.add_argument("--overlay",action="store_true")
    args=parser.parse_args()
    video_id=args.video.stem.removesuffix("-cam0")
    rows=[json.loads(s) for s in args.predictions.read_text(encoding="utf-8").splitlines()]
    chosen=[r for r in rows if r["id"]==video_id and r["category"]==args.category]
    if len(chosen)!=1:
        raise ValueError("Select one evaluated video and category")
    row=chosen[0]
    with np.load(args.scores,allow_pickle=False) as scores:
        curve=scores[row["key"]]
    args.output.mkdir(parents=True,exist_ok=False)
    plot_scores(curve,row,row["fps"],args.output/"frame-scores.png")
    if args.overlay:
        make_overlay(args.video,curve,row,args.output/"overlay.mp4")


if __name__ == "__main__":
    main()
