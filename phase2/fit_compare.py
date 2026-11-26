"""Fit query score fusion on fit videos, select on dev, and evaluate locked holdout."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.special import expit

from competition_metrics import decoder, evaluate, frame_index, interval_metrics, mask

BASELINES = ("lagovad", "clip", "xclip", "siglip2", "clip_normal_margin", "clip_temporal")
TRAINED = {"fusion": False, "fusion_temporal": True}
PROTOCOLS = {"threshold": (1,1.0,0), "hysteresis": (7,0.65,5)}


def read_splits(manifest, cache, required=('fit','dev','holdout')):
    raw = manifest.read_bytes()
    identity = json.loads((cache/"settings.json").read_bytes())
    if identity["manifest"] != sha256(raw).hexdigest():
        raise ValueError("Scoring cache and evaluation manifest differ")
    groups = {"fit": [], "dev": [], "holdout": []}
    sources, ids, timings = {}, set(), []
    for video in json.loads(raw)["videos"]:
        split = video["split"]
        if sources.setdefault(video["source_id"], split) != split or video["id"] in ids:
            raise ValueError("Repeated or cross-split source video")
        ids.add(video["id"])
        with np.load(cache/f"{video['id']}.npz", allow_pickle=False) as f:
            centers, scores, keys = f["centers"], f["scores"], f["query_keys"]
            timings.append(json.loads(f["timing"].item()))
        if scores.shape != (len(keys),len(centers),len(identity["streams"])) or not np.isfinite(scores).all():
            raise ValueError("Invalid cached model scores")
        index = frame_index(centers, video["frame_count"])
        queries = {q["category"]: q for q in video["queries"]}
        for (name,lang),raw_scores in zip(keys.tolist(), scores):
            query = queries[name]
            by_name = dict(zip(identity["streams"],raw_scores.T.astype(np.float64),strict=True))
            groups[split].append(dict(id=video["id"], category=name, variant=lang,
                                      text=query["text"][lang], intervals=query["intervals"],
                                      frame_count=video["frame_count"],fps=video["fps"],
                                      index=index, centers=centers, signals=by_name))
    if not all(groups[name] for name in required):
        raise ValueError("Required fit, dev, and holdout groups")
    return groups, timings, identity


def smooth(signal,n):
    return uniform_filter1d(signal, size=n, mode="nearest")


def core(row):
    s = row["signals"]
    return np.column_stack([s["clip"],s["xclip"],s["lagovad"],s["clip_normal_margin"],
                            s["anomaly_prior"], s["motion"], s["clip"]*expit(s["anomaly_prior"]), s["siglip2"]])


def transform(row, temporal):
    x = core(row)
    if temporal:
        # Explicit multi-scale temporal context, no access to other videos.
        x = np.column_stack([x, smooth(x[:,0],3),smooth(x[:,0],7),smooth(x[:,1],5),
                             smooth(x[:,2],5),smooth(x[:,5],5),x[:,0]-smooth(x[:,0],11)])
    return x


def fit(rows, temporal):
    representations = [transform(row,temporal) for row in rows]
    x = np.concatenate(representations)
    y = np.concatenate([mask(row["frame_count"],row["intervals"])[row["centers"]] for row in rows])
    if not y.any() or y.all():
        raise ValueError("Missing fit class")
    # Equal effective contribution per positive and negative class across fit frames.
    weight = np.where(y,0.5/y.sum(),0.5/(~y).sum())
    mean, scale = x.mean(0), np.maximum(x.std(0),1e-6)
    normalized = (x-mean)/scale
    normal = np.column_stack([normalized, np.ones(len(x))])
    strength = 0.08
    def objective(coef):
        output = normal@coef
        loss = weight@ (np.logaddexp(0,output)-y*output) + 0.5*strength*np.dot(coef[:-1],coef[:-1])
        gradient = normal.T @ (weight*(expit(output)-y))
        gradient[:-1] += strength*coef[:-1]
        return loss,gradient
    result = minimize(objective,np.zeros(normal.shape[1]),jac=True,method="L-BFGS-B",
                      options={"maxiter":300,"ftol":1e-12})
    if not result.success:
        raise RuntimeError(str(result.message))
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=result.x[:-1].tolist(),
                intercept=float(result.x[-1]),regularization=strength,temporal=temporal,
                fit_sample_frames=len(y),fit_positive_frames=int(y.sum()))


def curve(row, name, checks):
    signals = row["signals"]
    if name in checks:
        selection = checks[name]
        x = (transform(row, selection["temporal"]) - selection["mean"])/selection["scale"]
        short = expit(x @ selection["coef"] + selection["intercept"])
    elif name == "clip_temporal":
        short = (signals["clip"] + smooth(signals["clip"],3) + smooth(signals["clip"],7))/3
    elif name == "lagovad":
        short = expit(signals[name])
    else:
        short = signals[name]
    return short[row["index"]]


def choose(rows, scores, protocol_names):
    grid = np.unique(np.quantile(np.concatenate(scores),np.linspace(0,1,41)))
    grid = np.r_[grid, np.nextafter(grid[-1],np.inf)]
    options = []
    for name in protocol_names:
        for threshold in grid:
            intervals = [decoder(x,threshold,*PROTOCOLS[name]) for x in scores]
            metric = interval_metrics(rows,intervals)
            options.append((metric["mf1"],-metric["false_alarm_queries"],float(threshold),name,intervals))
    _,_,threshold,name,intervals = max(options,key=lambda x:x[:3])
    return dict(threshold=threshold, decoder=name, **evaluate(rows,scores,intervals))


def predict(rows, methods, checks, policies):
    results = {}
    for name in methods:
        selection = policies[name]
        scores = [curve(row,name,checks) for row in rows]
        guesses = [decoder(score,selection["threshold"],*PROTOCOLS[selection["decoder"]]) for score in scores]
        results[name] = (evaluate(rows,scores,guesses),scores,guesses)
    return results


def save_predictions(output, rows, scores, guesses):
    artifacts, records, errors = {}, [], []
    for i,(row,score,intervals) in enumerate(zip(rows,scores,guesses)):
        key = f"query_{i:03d}"
        artifacts[key] = score.astype("float32")
        record = {k:v for k,v in row.items() if k not in ("signals","index","centers")}
        record.update(key=key, predicted=intervals, score_min=float(np.min(score)), score_max=float(np.max(score)))
        records.append(record)
        if bool(intervals) != bool(row["intervals"]):
            errors.append(record)
    for name,content in (("predictions.jsonl",records),("errors.jsonl",errors)):
        (output/name).write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in content),encoding="utf-8")
    np.savez_compressed(output/"frame-scores.npz",**artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--closed-category-control", action="store_true", help="Allow a separate benchmark with no novel category")
    args = parser.parse_args()
    groups,timings,identity = read_splits(args.manifest,args.cache)
    fit_rows, dev, holdout = (groups[key] for key in ("fit","dev","holdout"))
    seen = {r["category"] for r in fit_rows}
    held = {r["category"] for r in holdout} - seen
    if (not held and not args.closed_category_control) or any(row["category"] in held for row in dev):
        raise ValueError("Expected a category held out from both fitting and development")
    candidates = (*BASELINES,*TRAINED)
    checks = {name:fit(fit_rows,temporal) for name,temporal in TRAINED.items()}
    policies = {name:choose(dev,[curve(row,name,checks) for row in dev],("threshold",)) for name in candidates}
    selected = max(candidates,key=lambda n: (policies[n]["score"],-policies[n]["false_alarm_queries"]))
    variants = (*candidates,"selected_hysteresis")
    policies["selected_hysteresis"] = choose(dev,[curve(row,selected,checks) for row in dev],("hysteresis",))
    # Fixed restoration of the selected score source for the decoder-only experiment.
    checks_for_run = checks.copy()
    def get_result(rows, name):
        if name == "selected_hysteresis":
            return predict(rows,(selected,),checks_for_run,{selected:policies[name]})[selected]
        return predict(rows,(name,),checks_for_run,policies)[name]
    best = max(variants,key=lambda n: (policies[n]["score"],-policies[n]["false_alarm_queries"]))
    args.output.mkdir(parents=True,exist_ok=False)
    lock = dict(dev_selected=best,score_source=selected if best=="selected_hysteresis" else best,
                policies=policies,adapters=checks,seen_categories=sorted(seen),held_categories=sorted(held),
                closed_category_control=args.closed_category_control,
                cache=identity)
    (args.output/"locked.json").write_text(json.dumps(lock,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    english = [row for row in holdout if row["variant"] == "en"]
    final = {name:get_result(english,name) for name in variants}
    breakdown = {}
    for variant in ("en","alt_en","zh","alt_zh"):
        rows = [row for row in holdout if row["variant"] == variant]
        breakdown[variant] = get_result(rows,best)[0]
    if held:
        breakdown["adaptation_held_category"] = get_result([row for row in english if row["category"] in held],best)[0]
    breakdown["adaptation_seen_categories"] = get_result([row for row in english if row["category"] in seen],best)[0]
    _, scores, guesses = final[best]
    save_predictions(args.output,english,scores,guesses)
    (args.output/"adapter.json").write_text(json.dumps(checks,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    stats = dict(**lock, holdout={name:result[0] for name,result in final.items()}, breakdown=breakdown,
                 query_counts={name:dict(Counter(r["variant"] for r in rows)) for name,rows in groups.items()},
                 timings=timings)
    (args.output/"summary.json").write_text(json.dumps(stats,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected":best,"held":sorted(held),"holdout":{
        name:{k:m[k] for k in ("roc_auc","ap","mf1","score","false_alarm_queries","negative_queries")}
        for name,(m,_,_) in final.items()
    }}, indent=2, allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
