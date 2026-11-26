"""Produce phase-6-compatible translated proposal inputs without touching old manifests."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from ground import run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("repo","street","indoor","cache","clip","qd","uni","uni_config","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    translations=json.loads((a.cache/"settings.json").read_bytes())["translations"]
    data=[]
    for root,path in ((a.repo/"data_external/avenue","phase4/evidence/avenue.json"),
                      (a.street,"reports/evidence/phase2-complex-manifest.json"),
                      (a.indoor,"reports/evidence/phase3-final-manifest.json")):
        original=json.loads((a.repo/path).read_bytes())
        rows=[]
        for row in original["videos"]:
            if row["split"]!="holdout":
                continue
            for q in row["queries"]:
                tx=translations[q["text"]["zh"]]
                q["text"].update(en=tx["direct"][0],zh=tx["normalized"][0])
            rows.append(row)
        target=a.output/Path(path).name
        target.write_text(json.dumps({"videos":rows},ensure_ascii=False),encoding="utf-8")
        data.append((root,target))
    for model,path,config in (("qd",a.qd,None),("uni",a.uni,a.uni_config)):
        target=a.output/f"{model}.json"
        run(SimpleNamespace(model=model,clip=a.clip,checkpoint=path,config=config,data=data,output=target))
        result=json.loads(target.read_bytes())
        for video in result["videos"].values():
            video["queries"]={key.rsplit("/",1)[0]+"/"+("direct" if key.endswith("/en") else "normalized"):v
                              for key,v in video["queries"].items()}
        target.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
