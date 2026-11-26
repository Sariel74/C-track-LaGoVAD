"""Train and evaluate lightweight heads over frozen multi-frame embeddings."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from competition_metrics import counts, decoder, evaluate, mask
from extract_features import NORMAL, peak_rss_mib
import extract_scores
from extract_scores import VARIANTS
from fit_compare import PROTOCOLS, choose, curve, read_splits, save_predictions
from temporal_head import Head

SEED = 7
EPOCHS = 50
SHORT_SECONDS = 1.0
MODES = ("mean", "temporal", "interaction", "normal", "rank")


class Matcher(nn.Module):
    """Compress 512/768-D frozen embeddings and optionally match them channel-wise."""
    def __init__(self, dims, mode):
        super().__init__()
        self.mode = mode
        channels = 16
        self.video = nn.Linear(dims[0], channels, bias=False)
        self.image = nn.Linear(dims[1], channels, bias=False)
        self.temporal = nn.Conv1d(channels, channels, 3, padding=1)
        self.output = nn.Linear(2*channels, 1)
        self.match = nn.Linear(2*channels, 1, bias=False)

    def forward(self, xframes, xclips, sframes, xtext, stext, xnormal, snormal):
        frames = self.video(xframes)
        if self.mode != "mean":
            frames = frames + F.gelu(self.temporal(frames.transpose(1,2)).transpose(1,2))
        v = frames.mean(1) + self.video(xclips)
        s = self.image(sframes)
        logits = self.output(torch.cat([F.gelu(v), F.gelu(s)], dim=-1)).squeeze(-1)
        if self.mode in ("interaction", "normal", "rank"):
            if self.mode in ("normal", "rank"):
                xtext, stext = xtext-xnormal, stext-snormal
            products = torch.cat([F.normalize(v, dim=-1)*F.normalize(self.video(xtext),dim=-1),
                                  F.normalize(s, dim=-1)*F.normalize(self.image(stext),dim=-1)],dim=-1)
            logits = logits + self.match(products).squeeze(-1)
        return logits


def inputs(features, query_index, lang):
    normal_index = -2 if lang.endswith("en") else -1
    return tuple(torch.from_numpy(features[key]) for key in ("xframes","xclips","sframes")) + (
        torch.from_numpy(features["xtext"][query_index]), torch.from_numpy(features["stext"][query_index]),
        torch.from_numpy(features["xtext"][normal_index]), torch.from_numpy(features["stext"][normal_index]))


def attach(groups, manifest, cache):
    settings = json.loads((cache/"settings.json").read_bytes())
    if settings["manifest"] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Embedding and score manifests differ")
    timings = {}
    by_video = defaultdict(list)
    for row in sum(groups.values(), []):
        by_video[row["id"]].append(row)
    for video, rows in by_video.items():
        with np.load(cache/f"{video}.npz", allow_pickle=False) as archive:
            features = {name: archive[name] for name in ("xframes","xclips","sframes","xtext","stext")}
            vocabulary = [tuple(key) for key in archive["query_keys"].tolist()]
            if len(vocabulary) != len(set(vocabulary)) or not np.array_equal(rows[0]["centers"],archive["centers"]):
                raise ValueError(f"Incompatible centers or query keys for {video}")
            if (features["xtext"].shape[0] != len(vocabulary)+len(NORMAL)
                    or features["stext"].shape[0] != len(vocabulary)+len(NORMAL)
                    or any(not np.isfinite(value).all() for value in features.values())):
                raise ValueError(f"Invalid embedding cache for {video}")
            timings[video] = json.loads(archive["timing"].item())
        for row in rows:
            row["features"] = inputs(features, vocabulary.index((row["category"],row["variant"])),row["variant"])
    return settings, timings


def fit(rows, mode):
    torch.manual_seed(SEED)
    dims = (rows[0]["features"][0].shape[-1], rows[0]["features"][2].shape[-1])
    model = Matcher(dims, mode)
    labels = [torch.tensor(mask(row["frame_count"],row["intervals"])[row["centers"]],dtype=torch.float32)
              for row in rows]
    positive = sum(int(y.sum()) for y in labels)
    total = sum(y.numel() for y in labels)
    if positive == 0 or positive == total:
        raise ValueError("Training needs positive and negative centers")
    weights = [torch.where(y > 0,0.5/positive,0.5/(total-positive)) for y in labels]
    pairs = [(i,j) for i,y in enumerate(labels) if y.any()
             for j,z in enumerate(labels) if rows[i]["id"] == rows[j]["id"] and not z.any()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.05)
    history = []
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        logits = [model(*r["features"]) for r in rows]
        loss = sum(F.binary_cross_entropy_with_logits(x,y,weight=w,reduction="sum")
                   for x,y,w in zip(logits,labels,weights,strict=True))
        if mode == "rank" and pairs:
            penalty = [F.softplus(0.5 - logits[i][labels[i].bool()].mean() + logits[j].max()) for i,j in pairs]
            loss = loss + 0.2*torch.stack(penalty).mean()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return model.eval(), dict(mode=mode,dims=dims,seed=SEED,epochs=EPOCHS,positive_centers=positive,
                              fit_centers=total,same_video_pairs=len(pairs),loss=history,
                              parameters=sum(p.numel() for p in model.parameters()))


@torch.inference_mode()
def predict(model, row):
    return model(*row["features"]).sigmoid().numpy().astype(np.float64)[row["index"]]


def localization(rows, predictions):
    short_total = short_hits = 0
    left_errors, right_errors = [], []
    for row, predicted in zip(rows,predictions,strict=True):
        for a,b in row["intervals"]:
            fps = row["fps"]
            if (b-a)/fps <= SHORT_SECONDS:
                short_total += 1
                short_hits += counts([(a,b)],predicted,(0.5,))[0][0]
            candidates = [(max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c)),c,d) for c,d in predicted]
            if candidates:
                iou,c,d = max(candidates)
                if iou >= 0.5:
                    left_errors.append(abs(a-c)/fps)
                    right_errors.append(abs(b-d)/fps)
    return dict(short_seconds=SHORT_SECONDS, short_count=short_total, short_hits=short_hits,
                short_recall=short_hits/short_total if short_total else None,
                boundary_matches=len(left_errors),
                start_mae_seconds=float(np.mean(left_errors)) if left_errors else None,
                end_mae_seconds=float(np.mean(right_errors)) if right_errors else None)


def measure(rows, scorer, policy):
    start = perf_counter()
    scores = [scorer(r) for r in rows]
    predictions = [decoder(x, policy["threshold"], *PROTOCOLS[policy["decoder"]]) for x in scores]
    duration = perf_counter()-start
    per_video = {}
    for video in dict.fromkeys(r["id"] for r in rows):
        indices = [i for i,r in enumerate(rows) if r["id"] == video]
        per_video[video] = evaluate([rows[i] for i in indices],[scores[i] for i in indices],
                                    [predictions[i] for i in indices])
    metrics = dict(**evaluate(rows,scores,predictions),**localization(rows,predictions),
                   cache_to_intervals_ms_per_video=1000*duration/len(per_video), per_video=per_video)
    return metrics, scores, predictions


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","bounded","street_manifest","street_scores","street_features",
                 "indoor_manifest","indoor_scores","indoor_features","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--extra-indoor", type=Path, nargs=3, metavar=("MANIFEST","SCORES","FEATURES"))
    parser.add_argument("--final-indoor", type=Path, nargs=3, metavar=("MANIFEST","SCORES","FEATURES"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    lock = json.loads(args.baseline.read_bytes())
    bounded_lock = json.loads(args.bounded.read_bytes())
    baseline_sha = sha256(args.baseline.read_bytes()).hexdigest()
    if bounded_lock["baseline_lock_sha256"] != baseline_sha:
        raise ValueError("Bounded head and frozen baseline differ")
    splits, baseline_times, score_id = read_splits(args.street_manifest,args.street_scores)
    scorer_bytes = Path(extract_scores.__file__).read_bytes()
    scorer_text = scorer_bytes.replace(b"\r\n",b"\n").rstrip(b"\n")
    compatible_score_code = {
        sha256(scorer_text.replace(b"\n",sep) + sep*end).hexdigest()
        for sep in (b"\n",b"\r\n") for end in (1,2)
    }
    compatible_score_code.add(sha256(scorer_bytes).hexdigest())
    if (any(lock["cache"][k] != score_id[k] for k in ("manifest","streams","xclip","siglip2"))
            or (lock["cache"]["score_code"] != score_id["score_code"]
                and not {lock["cache"]["score_code"],score_id["score_code"]} <= compatible_score_code)):
        raise ValueError("Street score cache differs from frozen baseline identity")
    identity, street_times = attach(splits,args.street_manifest,args.street_features)
    if any(identity[k] != score_id[k] for k in ("xclip","siglip2")):
        raise ValueError("Feature backbones differ from phase 2")
    sets = {"street":splits["holdout"]}
    execution = {"street":street_times}
    baseline_execution = {"street":baseline_times}
    source = {v["source_id"] for v in json.loads(args.street_manifest.read_bytes())["videos"]}
    tests = {"indoor":(args.indoor_manifest,args.indoor_scores,args.indoor_features)}
    if args.extra_indoor:
        tests["second_indoor"] = args.extra_indoor
    if args.final_indoor:
        tests["final_indoor"] = args.final_indoor
    # The archived scorer differs from the checked-in scorer only in line endings and a trailing blank.
    for name,(manifest,score_cache,feature_cache) in tests.items():
        manifest_sources = {v["source_id"] for v in json.loads(manifest.read_bytes())["videos"]}
        if source & manifest_sources:
            raise ValueError(f"Shared source in {name}")
        source.update(manifest_sources)
        groups, baseline_execution[name], other_score = read_splits(manifest,score_cache,required=("holdout",))
        if (any(other_score[k] != score_id[k] for k in ("streams","xclip","siglip2"))
                or (other_score["score_code"] != score_id["score_code"]
                    and not {other_score["score_code"],score_id["score_code"]} <= compatible_score_code)):
            raise ValueError("Independent scores must use the same backbones")
        other, execution[name] = attach(groups,manifest,feature_cache)
        if any(other[k] != identity[k] for k in identity if k != "manifest"):
            raise ValueError("Independent features must use the same extract settings")
        sets[name] = groups["holdout"]

    train,dev = ([r for r in splits[key] if r["variant"]=="en"] for key in ("fit","dev"))
    bounded_name = bounded_lock["selected"]
    bounded = Head(lock,bounded_lock["heads"][bounded_name])
    scorers = {"frozen":lambda r:curve(r,lock["score_source"],lock["adapters"]), "bounded":bounded.predict}
    policies = {"frozen":lock["policies"][lock["dev_selected"]], "bounded":bounded_lock["policies"][bounded_name]}
    args.output.mkdir(parents=True,exist_ok=False)
    heads = {}
    for mode in MODES:
        model, meta = fit(train,mode)
        scorer = lambda row, m=model:predict(m,row)
        scorers[mode] = scorer
        policies[mode] = choose(dev,[scorer(r) for r in dev],("hysteresis",))
        weights = args.output/f"{mode}.pt"
        torch.save(model.state_dict(),weights)
        heads[mode] = dict(**meta, sha256=sha256(weights.read_bytes()).hexdigest())
        print(json.dumps(dict(model=mode, final_train_loss=meta["loss"][-1],
                              dev_s=policies[mode]["score"]),allow_nan=False),flush=True)
    development = {n:measure(dev,s,policies[n])[0] for n,s in scorers.items()}
    winner = max(scorers,key=lambda n:(development[n]["score"],-development[n]["false_alarm_queries"]))
    new_winner = max(MODES,key=lambda n:(development[n]["score"],-development[n]["false_alarm_queries"]))
    config = dict(winner=winner, new_winner=new_winner,
                  policies={n:{k:p[k] for k in ("threshold","decoder")} for n,p in policies.items()},
                  feature_identity={k:v for k,v in identity.items() if k!="manifest"},
                  baseline_sha256=baseline_sha, bounded_sha256=sha256(args.bounded.read_bytes()).hexdigest(),
                  train_manifest_sha256=identity["manifest"], heads=heads, dev=development)
    dump(args.output/"locked.json",config)

    result = {}
    for split, examples in sets.items():
        result[split] = {}
        for lang in VARIANTS:
            rows = [r for r in examples if r["variant"]==lang]
            result[split][lang] = {}
            methods = ("frozen", "bounded", new_winner) if split=="final_indoor" else scorers
            for name in dict.fromkeys(methods):
                scorer = scorers[name]
                metrics,scores,guesses = measure(rows,scorer,policies[name])
                result[split][lang][name] = metrics
                out = args.output/f"{split}-{lang}-{name}"
                out.mkdir()
                shared = [{k:v for k,v in row.items() if k!="features"} for row in rows]
                save_predictions(out,shared,scores,guesses)
            names = ("en","alt_en") if lang.endswith("en") else ("zh","alt_zh")
            if lang == names[0] and split!="final_indoor":
                alternate = {(r["id"],r["category"]):r for r in examples if r["variant"]==names[1]}
                for name in ("frozen","normal"):
                    scorer = scorers[name]
                    def ensemble(row):
                        return (scorer(row)+scorer(alternate[row["id"],row["category"]]))/2
                    result[split][lang][f"{name}_two_texts"] = measure(rows,ensemble,policies[name])[0]
        print(json.dumps({split:{lang:{name:round(m["score"],4) for name,m in methods.items()}
                                  for lang,methods in result[split].items()}},allow_nan=False),flush=True)
    dump(args.output/"results.json",dict(results=result, extraction=execution,
                                        archived_baseline_extraction=baseline_execution, train_peak_rss_mib=peak_rss_mib()))


if __name__ == "__main__":
    main()
