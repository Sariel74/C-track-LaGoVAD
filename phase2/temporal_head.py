"""Fit small residual temporal heads against the frozen C-track score fusion."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from competition_metrics import decoder, evaluate, mask
from fit_compare import PROTOCOLS, choose, core, curve, read_splits, save_predictions

MODELS = {"pointwise": (1, False), "temporal": (5, False), "temporal_rank": (5, True)}
VARIANTS = ("en", "zh", "alt_en", "alt_zh")


class ResidualHead(nn.Module):
    def __init__(self, inputs, width, limit=None):
        super().__init__()
        self.limit = limit
        hidden = 8
        self.net = nn.Sequential(
            nn.Conv1d(inputs, hidden, width, padding=width // 2, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, width, dilation=2, padding=width-1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv1d(hidden, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, baseline):
        delta = self.net(features)[0, 0]
        if self.limit is not None:
            delta = self.limit * torch.tanh(delta / self.limit)
        return baseline + delta


class Head:
    def __init__(self, lock, state):
        self.state = state
        self.model = ResidualHead(len(state["mean"]), state["width"], state.get("limit"))
        if "weights" in state:
            self.model.load_state_dict({k: torch.tensor(v) for k, v in state["weights"].items()})
        self.lock = lock

    def inputs(self, row):
        x = (core(row) - self.state["mean"]) / self.state["std"]
        steps = dict(row, index=np.arange(len(x)))
        base = curve(steps, self.lock["score_source"], self.lock["adapters"])
        base = np.clip(base, 1e-5, 1-1e-5)
        return torch.tensor(x.T[None],dtype=torch.float32), torch.tensor(np.log(base/(1-base)),dtype=torch.float32)

    @torch.inference_mode()
    def predict(self, row):
        return self.model(*self.inputs(row)).sigmoid().numpy().astype(np.float64)[row["index"]]


def fit_head(rows, lock, width, rank, limit=None):
    features = np.concatenate([core(r) for r in rows])
    torch.manual_seed(7)
    head = Head(lock,dict(mean=features.mean(0).tolist(),std=np.maximum(features.std(0),1e-5).tolist(),width=width,limit=limit))
    prepared = [(row["id"], mask(row["frame_count"],row["intervals"])[row["centers"]], head.inputs(row))
                for row in rows]
    count = sum(len(y) for _, y, _ in prepared)
    positive = sum(int(y.sum()) for _, y, _ in prepared)
    if positive == 0 or positive == count:
        raise ValueError("Training requires positive and negative steps")
    labels = [torch.tensor(y,dtype=torch.float32) for _, y, _ in prepared]
    weights = [torch.where(y > 0,0.5/positive,0.5/(count-positive)) for y in labels]
    pairs = [(i,j) for i,(vid, y, _) in enumerate(prepared) if y.any()
             for j,(other, neg, _) in enumerate(prepared) if vid == other and not neg.any()]
    opt = torch.optim.AdamW(head.model.parameters(),lr=0.005, weight_decay=0.04)
    for _ in range(80):
        opt.zero_grad()
        output = [head.model(*entry) for _, _, entry in prepared]
        loss = sum(F.binary_cross_entropy_with_logits(s,y,weight=w,reduction="sum")
                   for s,y,w in zip(output,labels,weights,strict=True))
        if rank and pairs:
            contrast = [F.softplus(0.5 - output[i][labels[i].bool()].mean() + output[j].max()) for i,j in pairs]
            loss = loss + 0.2 * torch.stack(contrast).mean()
        if limit is not None:
            loss = loss + 0.8 * torch.stack([(s-entry[1]).square().mean() for s,(_,_,entry) in zip(output,prepared,strict=True)]).mean()
        loss.backward()
        opt.step()
    head.state.update(weights={k:v.tolist() for k,v in head.model.state_dict().items()},
                      fit_steps=count,positive_steps=positive,rank_weight=0.2 if rank else 0.0,
                      same_video_pairs=len(pairs),seed=7,epochs=80,
                      parameters=sum(x.numel() for x in head.model.parameters()))
    return head


def measure(rows, scorer, policy):
    start = perf_counter()
    scored = [scorer(row) for row in rows]
    spans = [decoder(x,policy["threshold"],*PROTOCOLS[policy["decoder"]]) for x in scored]
    latency = 1000*(perf_counter()-start)/len(rows)
    metrics = evaluate(rows,scored,spans)
    metrics["score_and_decode_ms_per_query"] = latency
    return metrics, scored, spans


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("lock","manifest","cache","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--external-manifest",type=Path)
    parser.add_argument("--external-cache",type=Path)
    parser.add_argument("--bounded",action="store_true",help="Compare only a bounded temporal residual against the frozen policy")
    args=parser.parse_args()
    torch.set_num_threads(2)
    lock=json.loads(args.lock.read_bytes())
    groups,_,identity=read_splits(args.manifest,args.cache)
    lock_keys=("manifest","xclip","siglip2","score_code","streams")
    if any(lock["cache"][k]!=identity[k] for k in lock_keys):
        raise ValueError("Training cache does not match the frozen baseline")
    train,dev=([r for r in groups[s] if r["variant"]=="en"] for s in ("fit","dev"))
    external=None
    if args.external_manifest and args.external_cache:
        separate,_,other=read_splits(args.external_manifest,args.external_cache,required=("holdout",))
        if any(identity[k]!=other[k] for k in lock_keys if k!="manifest") or identity["manifest"]==other["manifest"]:
            raise ValueError("External cache needs matching backbones and an independent dataset")
        external=separate["holdout"]
    elif args.external_manifest or args.external_cache:
        parser.error("Pass both external inputs or neither")
    base=lambda r:curve(r,lock["score_source"],lock["adapters"])
    options={"bounded_temporal":(5,True,0.35)} if args.bounded else MODELS
    heads={name:fit_head(train,lock,*settings) for name,settings in options.items()}
    scorers={"frozen":base, **{name:head.predict for name,head in heads.items()}}
    policies={"frozen":lock["policies"][lock["dev_selected"]]}
    for name,head in heads.items():
        policies[name]=choose(dev,[head.predict(r) for r in dev],("hysteresis",))
    dev_result={name:measure(dev,scorer,policies[name])[0] for name,scorer in scorers.items()}
    selected=max(scorers,key=lambda n:(dev_result[n]["score"],-dev_result[n]["false_alarm_queries"]))
    args.output.mkdir(parents=True,exist_ok=False)
    locked=dict(selected=selected,heads={name:head.state for name,head in heads.items()},
                policies=policies,dev=dev_result, baseline_lock_sha256=sha256(args.lock.read_bytes()).hexdigest())
    (args.output/"locked.json").write_text(json.dumps(locked,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    results={}
    splits={"street_holdout":groups["holdout"]}
    if external is not None:
        splits["fresh_indoor"]=external
    for split,examples in splits.items():
        results[split]={}
        for lang in VARIANTS:
            rows=[r for r in examples if r["variant"]==lang]
            results[split][lang]={}
            for name,scorer in scorers.items():
                stats, scores, guesses=measure(rows,scorer,policies[name])
                results[split][lang][name]=stats
                if lang in ("en","zh") and name in ("frozen",selected):
                    out=args.output/f"{split}-{lang}-{name}"
                    out.mkdir()
                    save_predictions(out,rows,scores,guesses)
    summary=dict(**locked,results=results)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"selected":selected,"results":{split:{lang:{n:round(m["score"],4) for n,m in group.items()}
                    for lang,group in data.items()} for split,data in results.items()}},indent=2))


if __name__ == "__main__":
    main()
