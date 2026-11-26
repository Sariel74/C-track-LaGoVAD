"""Build faithful query variants and cache identical-video CPU scoring."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import numpy as np
import torch

from extract_scores import Scorer, STREAMS, digest, read_frames
from translate_ablation import translate
from probe import EVENTS, GENERIC

MODES=("raw","direct","normalized","dual")
TERMS={"电动滑板车":"电动踏板车","滑板车":"踏板车","自行车":"自行车","滑板":"滑板"}
TERM_PATTERN=re.compile("|".join(TERMS))


def normalize(text):
    text=unicodedata.normalize("NFKC",text).strip()
    text=re.sub(r"^(?:请)?(?:检测是否有|检测有没有|检测|定位|查找|有没有|是否有)\s*", "",text, count=1) or text
    return TERM_PATTERN.sub(lambda m:TERMS[m[0]],text)


def variants(queries, translation):
    return {q:dict(raw=[q],direct=[translation[q]],normalized=[translation[normalize(q)]],
                   dual=[q,translation[normalize(q)]]) for q in queries}


def entries(dataset, video):
    if dataset=="avenue":
        output=[dict(key="generic",zh=GENERIC["zh"],en=GENERIC["en"],spans=video["queries"][0]["intervals"])]
        for start,end,en,negative,zh,zh_negative in EVENTS.get(video["id"],[]):
            output.extend((dict(key=f"{start}-target",en=en,zh=zh,spans=[[start,end]],pair=f"{start}-wrong"),
                           dict(key=f"{start}-wrong",en=negative,zh=zh_negative,spans=None)))
        return output
    return [dict(key=q["category"],zh=q["text"]["zh"],en=q["text"]["en"],spans=q["intervals"]) for q in video["queries"]]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("repo","street","indoor","xclip","siglip","translator","output"):
        ap.add_argument(n,type=Path)
    ap.add_argument("--threads",type=int,default=8)
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    jobs=[]
    for dataset, root, manifest in (
        ("avenue",a.repo/"data_external/avenue",a.repo/"phase4/evidence/avenue.json"),
        ("indoor",a.indoor,a.repo/"reports/evidence/phase3-final-manifest.json"),
        ("street",a.street,a.repo/"reports/evidence/phase2-complex-manifest.json"),
    ):
        for v in json.loads(manifest.read_bytes())["videos"]:
            if v["split"]=="holdout":
                jobs.append((dataset,root,v,entries(dataset,v)))
    corpus=sorted({e["zh"] for _,_,_,es in jobs for e in es})
    start=perf_counter()
    translation=translate(a.translator,sorted(set(corpus)|{normalize(q) for q in corpus}))
    elapsed=perf_counter()-start
    modes=variants(corpus,translation)
    a.output.mkdir(parents=True,exist_ok=False)
    settings=dict(translations=modes,normalized_inputs={q:normalize(q) for q in corpus},
                  elapsed_seconds=elapsed,unique_input_count=len(translation),streams=STREAMS,
                  xclip=digest(a.xclip/"model.safetensors"),siglip2=digest(a.siglip/"model.safetensors"),
                  translator=digest(a.translator/"pytorch_model.bin"))
    (a.output/"settings.json").write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding="utf-8")
    scorer=Scorer(torch.device("cpu"),a.xclip,a.siglip)
    for dataset,root,v,es in jobs:
        start=perf_counter()
        path=root/v["file"]
        if digest(path)!=v["sha256"]:
            raise ValueError(f'Media changed: {v["id"]}')
        frames=read_frames(path,v["frame_count"],v["fps"])
        centers=np.arange(4,len(frames),8)
        texts=list(dict.fromkeys(p for e in es for p in [e["en"],*[t for m in MODES for t in modes[e["zh"]][m]]]))
        scores,times=scorer.run(frames,centers,texts)
        record=dict(dataset=dataset,id=v["id"],source_id=v["source_id"],fps=v["fps"],sha256=v["sha256"],
                    frames=len(frames),centers=centers.tolist(),queries=es,texts=texts,timing=times,
                    elapsed_seconds=perf_counter()-start,scores=scores.tolist())
        (a.output/f'{v["id"]}.json').write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        print(json.dumps(dict(dataset=dataset,id=v["id"],seconds=record["elapsed_seconds"],prompts=len(texts))),flush=True)


if __name__=="__main__":
    main()
