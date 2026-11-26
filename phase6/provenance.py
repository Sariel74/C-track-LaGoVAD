"""Summarize raw-window coverage and record auditable run provenance."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def coverage(run):
    result={}
    for language in ("en","zh"):
        hits={}
        for name,video in run["videos"].items():
            if video["split"]!="holdout":
                continue
            fps=video["fps"]
            for key,q in video["queries"].items():
                if not key.endswith("/"+language):
                    continue
                windows=[(a,b) for a,b in q["windows_seconds"] if b>a]
                for a,b in q["gt"]:
                    a,b=a/fps,b/fps
                    best=max((max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c)) for c,d in windows),default=0)
                    hits.setdefault(name, []).append(dict(query=key,seconds=[a,b],best_raw_iou=best))
        events=[e for rows in hits.values() for e in rows]
        short=[e for e in events if e["seconds"][1]-e["seconds"][0]<=1+1e-9]
        result[language]=dict(per_video=hits,raw_candidate_hits_at_05=sum(e["best_raw_iou"]>=.5 for e in events),
                              events=len(events),short_candidate_hits_at_05=sum(e["best_raw_iou"]>=.5 for e in short),
                              short_events=len(short))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("work","previous","repo","output"):
        ap.add_argument(key,type=Path)
    a=ap.parse_args()
    runs={n:load(a.work/f) for n,f in (("qd","qd.json"),("uni","uni-official-anchor.json"))}
    models={}
    logs={}
    for n,run in runs.items():
        path=a.work/f"{n}.ckpt"
        assert sha(path)==run["sha256"]
        source={"qd":"https://zenodo.org/records/13960580/files/clip_qd_detr_qvhighlight.ckpt",
                "uni":"https://drive.google.com/file/d/1gy8wKqA9gcYbk3tHewXX5qZ9SQAFhk6J/view"}[n]
        revision={"qd":"9b04316efe436d0cd4082e565e22b75f5f8bdb98",
                  "uni":"32659ac7aeba21742a63274f30eba785fc57e247"}[n]
        models[n]=dict(source=source,revision=revision,sha256=run["sha256"],bytes=path.stat().st_size,
                       config_sha256=run["config_sha256"],clip_seconds=run["clip_seconds"])
        logs[n]=dict(raw_window_coverage=coverage(run),
                     media={v:{k:r[k] for k in ("split","source","file_sha256","initial_seconds","peak_rss_mib")}
                            for v,r in run["videos"].items()},
                     warm_cpu_seconds_median=median(x["initial_seconds"]+sum(q["query_seconds"] for q in x["queries"].values())
                                                   for x in run["videos"].values()),
                     peak_rss_mib=max(x["peak_rss_mib"] for x in run["videos"].values()),
                     raw_videos=len(run["videos"]),gpu_mib=None)
    for name,path in (("clip_b32",a.previous/"ViT-B-32.pt"),("phase5_lock",a.repo/"phase5/evidence/lock.json"),
                      ("clip_b16",a.repo/"clip16/pytorch_model.bin"),("lagovad",a.repo/"upstream/ckpts/best.ckpt")):
        if path.is_file():
            models[name]=dict(sha256=sha(path),bytes=path.stat().st_size)
    logs["correction"]=dict(detail="UniVTG anchors changed from generic midpoint to source timestamp expression",
                            initial_results=load(a.work/"evaluation/results.json")["results"])
    logs["environment"]=dict(seed=7,device="cpu",python="3.14.7",torch="2.15.0+cpu")
    for name,d in (("model_manifest.json",models),("experiment_log.json",logs)):
        (a.output/name).write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    main()
