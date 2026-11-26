"""Audit public UR Fall RGB previews against the original camera-0 posture labels."""
import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
import ssl
from urllib.request import urlopen

import av
import certifi
import numpy as np

from competition_metrics import spans

ROOT = "https://fenix.ur.edu.pl/mkepski/ds/data/"
TEXT = {"en":"A person falls onto the floor and remains down.",
        "zh":"检测有人跌倒在地并且没有立刻起身",
        "alt_en":"Someone drops to the ground in a fall and lies there.",
        "alt_zh":"有没有人失去平衡倒在地上没有马上起身"}


def fetch(path, limit):
    if path.exists():
        return
    with urlopen(ROOT+path.name,context=ssl.create_default_context(cafile=certifi.where()),timeout=20) as data:
        size = data.headers.get("Content-Length")
        if size is not None and int(size) > limit:
            raise OSError(f"Publisher object exceeds byte limit: {path.name}")
        body = data.read(limit+1)
    if not 0 < len(body) <= limit or (size is not None and len(body) != int(size)):
        raise OSError(f"Invalid publisher transfer for {path.name}")
    tmp=path.with_suffix(".partial")
    tmp.write_bytes(body)
    tmp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--new-holdout",action="store_true")
    parser.add_argument("--holdout-start",type=int,default=11)
    parser.add_argument("--adl-controls",action="store_true",help="Choose up to four frame-aligned ADL clips from 19–26")
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--group",choices=("adl","fall"))
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    rows, skipped = [], []
    for group, file in (("adl","urfall-cam0-adls.csv"),("fall","urfall-cam0-falls.csv")):
        if (args.group and group != args.group) or (args.adl_controls and group != "adl"):
            continue
        if args.download:
            fetch(args.root/file, 2_000_000)
        gt = defaultdict(dict)
        with (args.root/file).open(encoding="utf-8-sig",newline="") as stream:
            for v,num,state,*_ in csv.reader(stream):
                ix=int(num)
                if ix in gt[v]:
                    raise ValueError(f"Repeated publisher label for {v}, frame {ix}")
                gt[v][ix]=int(state)
        indices = range(19,27) if args.adl_controls else (range(args.holdout_start,args.holdout_start+4) if args.new_holdout else range(5,11))
        for i in indices:
            if args.adl_controls and len(rows) >= 4:
                break
            sample=f"{group}-{i:02d}"
            name=f"{sample}-cam0.mp4"
            media=args.root/name
            if args.download:
                fetch(media, 12_000_000)
            if not media.exists():
                skipped.append({"id":sample,"reason":"Missing official preview"})
                continue
            with av.open(str(media)) as container:
                video=container.streams.video[0]
                n=sum(1 for _ in container.decode(video))
                rate=float(video.average_rate)
            labeled=gt[sample]
            if set(labeled) != set(range(1,n+1)):
                skipped.append({"id":sample,"reason":"RGB preview and depth-label frame numbers do not agree",
                                "frames":n,"label_rows":len(labeled)})
                continue
            values=np.array([labeled[j] for j in range(1,n+1)])
            if not np.isin(values,[-1,0,1]).all():
                raise ValueError(f"Unknown status for {sample}")
            targets=spans(values>=0) if group=="fall" else []
            if group=="fall" and (not targets or not (values==0).any() or not (values==1).any()):
                skipped.append({"id":sample,"reason":"Missing onset or lying label","frames":n})
                continue
            split="holdout" if args.new_holdout or args.adl_controls else "fit" if i<=6 else "dev" if i<=8 else "holdout"
            rows.append(dict(id=sample,file=name,source_id=sample,split=split,frame_count=n,fps=rate,
                sha256=digest(media),source_url=ROOT+name,annotation_sha256=digest(args.root/file),
                queries=[dict(category="fall",text=TEXT,intervals=targets)]))
    record=dict(source_url=ROOT, license="CC-BY-NC-SA-4.0", videos=rows, skipped=skipped)
    args.output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"valid":len(rows),"skipped":skipped},ensure_ascii=False))


if __name__ == "__main__":
    main()
