"""Package benchmark predictions and produce comparable static plots."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    report=json.loads((args.run/"report.json").read_bytes())
    config=json.loads((args.run/"lock.json").read_bytes())
    records=[]
    for path in sorted(args.run.glob("*/predictions.jsonl")):
        with np.load(path.parent/"frame-scores.npz",allow_pickle=False) as arrays:
            for row in map(json.loads,path.read_text(encoding="utf-8").splitlines()):
                score=arrays[row["key"]]
                assert len(score)==row["frame_count"] and np.isfinite(score).all()
                changes=np.r_[0,np.flatnonzero(np.diff(score)!=0)+1]
                records.append(dict(run=path.parent.name,video=row["id"],category=row["category"],
                    language=row["variant"],frames=len(score),predicted=row["predicted"],
                    score_runs=[[int(i),float(score[i])] for i in changes]))
    with (args.output/"predictions.jsonl").open("w",encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
    report["prediction_rows"]=len(records)
    report["predictions_sha256"]=sha256((args.output/"predictions.jsonl").read_bytes()).hexdigest()
    (args.output/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    splits=report["results"]
    chosen=config["selected"]
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    for (scene,lang),ax in zip((("street","en"),("indoor","zh"),("avenue_8","en")),axes.flat):
        methods=splits[scene][lang]
        names=list(methods)
        x=np.arange(len(names))
        ax.bar(x-.18,[methods[n]["score"] for n in names], .36,label="Score S",color="#176987")
        ax.bar(x+.18,[methods[n]["false_alarm_rate"] for n in names],.36,label="Absent-query alarms",color="#d88654")
        ax.set_xticks(x,names,rotation=40,ha="right",fontsize=8)
        ax.set(ylim=(0,1.05),title=f"{scene} / {lang.upper()}")
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend()
    ax=axes[1,1]
    methods=[splits[f"avenue_{stride}"]["en"][chosen] for stride in (8,4,2)]+[splits["avenue_2"]["en"]["adaptive"]]
    ax.bar(["8","4","2","adaptive"],[m["durations"]["<=1s"]["recall"] for m in methods],color="#176987")
    ax.set(ylim=(0,1.05),title="Avenue short-interval recall at IoU 0.5",ylabel="Recall")
    fig.savefig(args.output/"comparison.png",dpi=135)
    for stride,rows in report["avenue_extraction"].items():
        print(stride,median(t["seconds"] for t in rows.values()),max(t["peak_rss_mib"] for t in rows.values()))


if __name__=="__main__":
    main()
