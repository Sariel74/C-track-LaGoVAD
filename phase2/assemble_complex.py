"""Assemble the exact ComplexVAD pilot and three annotation-negative context clips."""
import argparse
import json
from pathlib import Path

import av
import numpy as np

from stage_complex import PILOT, labels, make_excerpt, sha

NORMAL_CONTEXT = ("4272", "4229", "4287")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("annotation_root",type=Path)
    args=parser.parse_args()
    owner={name:json.loads((args.root/f"manifest-{name}.json").read_bytes()) for name,_,_ in PILOT}
    rows=[doc["videos"][0] for doc in owner.values()]
    for row in list(rows):
        name = row["id"]
        if name not in NORMAL_CONTEXT:
            continue
        annotation=json.loads((args.annotation_root/f"{name}_annotation.json").read_bytes())
        active=set().union(*labels(annotation).values())
        # Prefer nearby context with one second of margin from the selected event crop.
        stop=row["source_span"][0]-30
        starts=[stop-210,*range(0, int(annotation["total_frames"])-210,210)]
        for start in starts:
            end=start+210
            if (start >= 0 and (end <= row["source_span"][0] or start >= row["source_span"][1])
                    and all(i not in active for i in range(max(0,start-30),end+30))):
                break
        else:
            raise ValueError(f"No unannotated negative context available for {name}")
        media=args.root/"originals"/f"{name}.mp4"
        clip=args.root/"videos"/f"{name}-context.mp4"
        rate, times=make_excerpt(media,clip,start,end,annotation["total_frames"])
        with av.open(str(clip)) as check:
            count=sum(1 for _ in check.decode(video=0))
        if count!=210 or not np.isfinite(times).all():
            raise ValueError(f"Context decoding mismatch for {name}")
        context=dict(row,id=f"{name}-context",file=f"videos/{clip.name}",frame_count=count,fps=rate,
                     sha256=sha(clip),source_span=[start,end],source_time_bounds=times,
                     selection="no publisher track anywhere in crop",
                     queries=[dict(item, intervals=[]) for item in row["queries"]])
        rows.append(context)
    assert len(rows) == len(PILOT)+len(NORMAL_CONTEXT)
    body=dict(source_url=next(iter(owner.values()))["source_url"],license="CC-BY-SA-4.0",
              original_credit="Mitsubishi Electric Research Laboratories (MERL), 2024",
              videos=rows)
    target=args.root/"manifest.json"
    with target.open("x",encoding="utf-8") as file:
        file.write(json.dumps(body,ensure_ascii=False,indent=2)+"\n")
    print(f"{len(rows)} clips, {len(PILOT)} distinct original videos")


if __name__ == "__main__":
    main()
