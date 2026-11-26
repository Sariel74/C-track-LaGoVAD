"""Audit archived phase 4 predictions and isolate score versus decoder failures."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from competition_metrics import decoder, evaluate, frame_index, frame_metrics, mask
from extract_scores import digest
from probe import EVENTS


def iou(a,b,c,d):
    return max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c))


def best(interval, guesses):
    return max((iou(*interval,*r) for r in guesses),default=0.0)


def read(path):
    return json.loads(path.read_bytes())


def expand(row):
    a=np.array(row["score_runs"])
    indices=a[:,0].astype(int)
    if indices[0]!=0 or np.any(np.diff(indices)<=0) or indices[-1]>=row["frames"]:
        raise ValueError("Invalid archived score encoding")
    return np.repeat(a[:,1],np.diff(np.r_[indices,row["frames"]]))


def reference_ranking(scores, labels):
    positives, negatives=scores[labels],scores[~labels]
    if not len(positives) or not len(negatives):
        raise ValueError("Reference ranking requires two classes")
    pair=positives[:,None]-negatives
    auc=float(np.mean((pair>0)+.5*(pair==0)))
    ap=float(np.mean([np.sum(positives>=v)/np.sum(scores>=v) for v in positives]))
    return auc,ap


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","phase3","phase4","fresh","output"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    root=args.repo/"phase4/evidence"
    manifest=read(root/"avenue.json")["videos"]
    source=read(root/"results.json")
    config=read(root/"lock.json")
    assert digest(root/"predictions.jsonl")==source["predictions_sha256"]
    for base, filename, schema in ((args.phase3,"locked.json","sha256"),(args.phase4/"locked-eval","lock.json","weight_sha256")):
        for name, meta in read(base/filename)["heads"].items():
            path=base/f"{name}.pt"
            assert digest(path)==meta[schema]
    inventory={f"phase{phase}/{path.name}":dict(bytes=path.stat().st_size,sha256=digest(path))
               for phase,base in ((3,args.phase3),(4,args.phase4/"locked-eval")) for path in base.glob("*.pt")}

    all_runs=defaultdict(list)
    for r in map(json.loads,(root/"predictions.jsonl").read_text(encoding="utf-8").splitlines()):
        all_runs[r["run"]].append(r)
    diagnostics=[]
    stats={}
    curves={}
    normals={}
    checks=0
    for run, rows in all_runs.items():
        scene,lang,model=run.split("-",2)
        if not scene.startswith("avenue"):
            continue
        ordered={r["video"]:r for r in rows}
        scores=[expand(ordered[v["id"]]) for v in manifest]
        prediction=[ordered[v["id"]]["predicted"] for v in manifest]
        sample=[dict(id=v["id"],frame_count=v["frame_count"],intervals=v["queries"][0]["intervals"]) for v in manifest]
        summary=evaluate(sample,scores,prediction)
        stored=source["results"][scene][lang][model]
        for k in ("roc_auc","ap","mf1","score"):
            # Float32 archive may merge threshold-score ties. Retain the measured difference.
            if abs(summary[k]-stored[k])>0.002:
                raise ValueError((run,k,summary[k],stored[k]))
        assert summary["iou"]==stored["iou"]
        if scene=="avenue_8" and model in ("frozen","rank","cross","margin"):
            y=np.concatenate([mask(r["frame_count"],r["intervals"]) for r in sample])
            assert np.allclose(reference_ranking(np.concatenate(scores),y),
                               (summary["roc_auc"],summary["ap"]), atol=1e-12)
        checks+=1
        curves[run]=dict(zip(ordered.keys(),(expand(x) for x in ordered.values()),strict=True))
        if scene=="avenue_8" and lang in ("en","zh"):
            normals[run]={v["id"]:dict(p50=float(np.median(s)),p95=float(np.quantile(s,.95)),max=float(s.max()),
                                      interval_count=len(g),whole_clip=bool(g and g==[[0,len(s)]]))
                          for v,s,g in zip(manifest,scores,prediction,strict=True) if not v["queries"][0]["intervals"]}
    for row in manifest:
        name=row["id"]
        packet=read(args.fresh/f"{name}.json")
        keys=list(packet["terms"])
        raw=np.asarray(packet["scores"])
        short=np.asarray(packet["xclip_short"])
        streams=packet["streams"]
        centers=np.asarray(packet["centers"])
        index=frame_index(centers,packet["frames"])
        label=mask(packet["frames"],row["queries"][0]["intervals"])
        def series(query,model):
            p=keys.index(query)
            return (short[p] if model=="xclip_short" else raw[p,:,streams.index(model)])[index]
        for lang in ("en","zh"):
            if not label.any():
                normals[f"raw-{name}-{lang}"]={m:dict(normal=float(series(f"normal-{lang}",m).mean()),
                                                     generic=float(series(f"generic-{lang}",m).mean()))
                                             for m in ("clip","xclip","siglip2","lagovad")}
        if name not in EVENTS:
            continue
        for a,b,*_ in EVENTS[name]:
            details=dict(video=name,frames=packet["frames"],fps=packet["fps"],pts_start=packet["pts_start"],
                         max_pts_error_seconds=packet["pts_error"],gt=[a,b],seconds=[a/packet["fps"],b/packet["fps"]],
                         centers={},matching={},decoder={},archived_models={})
            for size in (8,4,2):
                with np.load(args.phase4/f"avenue-{size}"/f"{name}.npz",allow_pickle=False) as cache:
                    c=cache["centers"]
                assert np.array_equal(c,np.arange(4,packet["frames"],size))
                details["centers"][str(size)]=c[(c>=a)&(c<b)].tolist()
            bg=np.arange(len(label))
            bg=(bg>=max(0,a-25))&(bg<min(len(label),b+25))&~label
            for lang in ("en","zh"):
                details["matching"][lang]={}
                for m in ("clip","xclip","xclip_short","siglip2","lagovad","anomaly_prior"):
                    target=series(f"{a}-target-{lang}",m)
                    wrong=series(f"{a}-wrong-{lang}",m)
                    generic=series(f"generic-{lang}",m)
                    normal=series(f"normal-{lang}",m)
                    select=bg.copy()
                    select[a:b]=True
                    y=np.arange(a,b)
                    what=dict(target=float(target[a:b].mean()),wrong=float(wrong[a:b].mean()),
                              normal=float(normal[a:b].mean()),generic=float(generic[a:b].mean()),
                              target_minus_wrong=float((target[a:b]-wrong[a:b]).mean()),
                              generic_local_auc=frame_metrics(generic[select],np.isin(np.flatnonzero(select),y))["roc_auc"])
                    details["matching"][lang][m]=what
                for scene in ("avenue_8","avenue_4","avenue_2"):
                    run=f"{scene}-{lang}-margin"
                    score=curves[run][name]
                    gt=all_runs[run]
                    old=next(r["predicted"] for r in gt if r["video"]==name)
                    threshold=config["policies"]["margin"]["threshold"]
                    exact=decoder(score,threshold,7,.65,5)
                    assert old==exact
                    all_open=decoder(score,threshold,1,1,0)
                    details["decoder"][f"{scene}-{lang}"]=dict(threshold=threshold,event_max=float(score[a:b].max()),
                        global_max=float(score.max()),above_high_event=int((score[a:b]>=threshold).sum()),
                        locked=old,best_iou=best((a,b),old),same_threshold_no_hysteresis_iou=best((a,b),all_open))
                for m in ("frozen","bounded","rank","cross","augmented"):
                    run=f"avenue_8-{lang}-{m}"
                    r=next(r for r in all_runs[run] if r["video"]==name)
                    s=curves[run][name]
                    details["archived_models"][f"{m}-{lang}"]=dict(peak=float(s[a:b].max()),predicted=r["predicted"],
                                                                   iou=best((a,b),r["predicted"]))
            diagnostics.append(details)
        fig,axs=plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
        t=np.arange(packet["frames"])/packet["fps"]
        ax=axs[0]
        ax.plot(t,expit(series("generic-en","anomaly_prior")),label="LaGoVAD generic prior")
        ax.plot(t,expit(series("generic-en","lagovad")),label="LaGoVAD phase-4 generic query")
        ax.legend(loc="upper left")
        axs[1].plot(t,series("generic-en","siglip2"),label="SigLIP 2 generic")
        axs[1].plot(t,series("normal-en","siglip2"),label="SigLIP 2 normal")
        for a,b,*_ in EVENTS[name]:
            overlay=(t>=max(0,a-10)/packet["fps"])&(t<(b+10)/packet["fps"])
            axs[1].plot(t[overlay],series(f"{a}-target-en","siglip2")[overlay],color="#168558",
                        label="Event-specific query" if a==EVENTS[name][0][0] else None)
            axs[1].plot(t[overlay],series(f"{a}-wrong-en","siglip2")[overlay],color="#cc6040",
                        label="Hard negative" if a==EVENTS[name][0][0] else None)
        axs[1].legend(loc="upper left",ncols=2)
        ax=axs[2]
        for m in ("frozen","rank","cross","margin"):
            ax.plot(t,curves[f"avenue_8-en-{m}"][name],label=m)
        ax.axhline(config["policies"]["margin"]["threshold"],ls=":",color="black",label="Locked margin threshold")
        ax.legend(loc="upper left",ncols=3)
        for axis in axs:
            for a,b in row["queries"][0]["intervals"]:
                axis.axvspan(a/packet["fps"],b/packet["fps"],alpha=.12,color="#fc8a18")
        for m,color,level in (("frozen","#0777a4",.03),("cross","#2f8735",.06),("margin","#a43868",.09)):
            archived=next(r for r in all_runs[f"avenue_8-en-{m}"] if r["video"]==name)
            for a,b in archived["predicted"]:
                ax.hlines(level,a/packet["fps"],b/packet["fps"],color=color,linewidth=3)
        ax.set_xlabel("Seconds from first frame")
        fig.suptitle(name)
        fig.savefig(args.output/f"{name}.png",dpi=135)
        plt.close(fig)
    assert len(diagnostics)==6
    for lang in ("en","zh"):
        stats[lang]={m:dict(query_wins=sum(e["matching"][lang][m]["target_minus_wrong"]>0 for e in diagnostics),
                            locally_ranked=sum((e["matching"][lang][m]["generic_local_auc"] or 0)>.5 for e in diagnostics))
                     for m in diagnostics[0]["matching"][lang]}
    result=dict(avenue_archive_groups=checks,checkpoint_inventory=inventory,events=diagnostics,
                semantic_summary=stats,normal_distributions=normals)
    (args.output/"diagnostics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
