"""Inventory existing labels and lock an Avenue CPU subset before scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from avenue_baseline import indexed_files, frame_labels, video_info, videos
from competition_metrics import spans
from extract_scores import digest

TEXT = {"en":"An unusual action occurs in the scene.",
        "zh":"画面中发生了异常行为。",
        "alt_en":"Someone behaves unusually in the video.",
        "alt_zh":"视频里有人做出了不寻常的举动。"}


def inventory(rows):
    intervals = Counter()
    categories = Counter()
    for row in rows:
        for query in row["queries"]:
            for a,b in query["intervals"]:
                t = (b-a)/row["fps"]
                intervals["<=1s" if t<=1 else "1-2s" if t<=2 else ">2s"] += 1
                categories[query["category"]] += 1
    abnormal = sum(any(q["intervals"] for q in r["queries"]) for r in rows)
    return dict(count=len(rows), abnormal=abnormal, normal=len(rows)-abnormal,
                intervals=dict(intervals), categories=dict(categories))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("avenue","shanghai","output"):
        ap.add_argument(k,type=Path)
    ap.add_argument("existing",nargs="+",type=Path)
    args=ap.parse_args()
    train=videos(args.avenue,"training",16)
    test=videos(args.avenue,"testing",21)
    labels=indexed_files(args.avenue,"*_label.mat","_label.mat",21)
    rows=[]
    for split, group in (("train",train),("test",test)):
        for n, path in group.items():
            info=video_info(path,args.avenue)
            y=frame_labels(labels[n]) if split=="test" else np.zeros(info["frames"],dtype=bool)
            if len(y)!=info["frames"]:
                raise ValueError(f"Label length differs for {split}-{n}")
            key=f"avenue-{split}-{n:02}"
            rows.append(dict(id=key,source_id=key,camera="avenue",split="holdout",file=info["path"],
                             frame_count=len(y),fps=info["fps"],sha256=digest(path),
                             annotation_sha256=digest(labels[n]) if split=="test" else None,
                             queries=[dict(category="generic",text=TEXT,intervals=spans(y))]))
    # Fixed resource budget. Select the shortest three positive videos with a <=1 s
    # episode, plus three shortest official-normal videos; sort ties by ID.
    ordered=sorted(rows,key=lambda r:(r["frame_count"],r["id"]))
    positive=[r for r in ordered if any(b-a<=r["fps"] for a,b in r["queries"][0]["intervals"])][:3]
    negative=[r for r in ordered if "-train-" in r["id"] and not r["queries"][0]["intervals"]][:3]
    shanghai = json.loads((args.shanghai/"frame_manifest.json").read_bytes())["videos"]
    shlabels=[np.load(args.shanghai/"test_frame_mask"/f"{key}.npy",allow_pickle=False) for key in shanghai]
    if any(len(y)!=row["frames"] for y,row in zip(shlabels,shanghai.values(),strict=True)):
        raise ValueError("ShanghaiTech label length mismatch")
    record=dict(selection="three shortest videos with annotated <=1 s events, three shortest official-normal videos",
                provenance="https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html",
                videos=positive+negative,avenue_inventory=inventory(rows),
                shanghai=dict(count=len(shlabels),abnormal=sum(bool(y.any()) for y in shlabels),
                              normal=sum(not y.any() for y in shlabels),scenes=len({i.split("_")[0] for i in shanghai}),
                              only_cached_stride_8=True),
                prior={p.stem:inventory(json.loads(p.read_bytes())["videos"]) for p in args.existing})
    args.output.write_bytes((json.dumps(record,indent=2,ensure_ascii=False)+"\n").encode())
    print(json.dumps({k:v for k,v in record.items() if k!="videos"}))
    print([(r["id"],r["frame_count"]) for r in record["videos"]])


if __name__=="__main__":
    main()
