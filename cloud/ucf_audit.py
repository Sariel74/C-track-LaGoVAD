"""Verify saved official UCF scores and compute diagnostics from the pinned labels."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from torchmetrics.functional.classification import binary_auroc, binary_average_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run
    results = run/'official-results'
    annotations = json.loads((run/'data/other_datasets/ucf_test_anno.json').read_bytes())
    anno = {Path(row['video_path']).stem: row for row in annotations}
    with (results/'test-features.csv').open(encoding='utf-8',newline='') as f:
        features = {Path(row['video']).stem: row for row in csv.DictReader(f)}
    verified = {}
    failures = []
    for line in (run/'download.jsonl').read_text().splitlines():
        row = json.loads(line)
        if 'error' in row:
            failures.append(row)
        else:
            verified[Path(row['video']).stem] = row
    scores = defaultdict(list)
    predicted_rows = list(map(json.loads, (results/'predictions.jsonl').read_text().splitlines()))
    for row in predicted_rows:
        before = scores[row['video']]
        values = row['anomaly_scores']
        if (row['feature_start'] != len(before) or len(before)%512 or not 0<len(values)<=512
                or len(values)!=row['steps'] or not all(math.isfinite(x) and 0<=x<=1 for x in values)):
            raise ValueError(f'Invalid saved block for {row["video"]}')
        before.extend(values)
    if not (anno.keys()==features.keys()==verified.keys()==scores.keys() and len(anno)==290):
        raise ValueError('Expected the same 290 unique videos in all artifacts')
    if sum(bool(row['anomaly_span']) for row in annotations)!=140 or sum(len(row['anomaly_span']) for row in annotations)!=156:
        raise ValueError('Unexpected official ground truth counts')
    targets=[]
    predictions=[]
    rows=[]
    for name,row in anno.items():
        video=features[name]
        media=verified[name]
        n=int(video['feature_steps'])
        if len(scores[name])!=n or video['sha256']!=media['sha256']:
            raise ValueError(f'Video SHA or feature count mismatch: {name}')
        gt=torch.zeros(n,dtype=torch.int64)
        intervals=torch.round(torch.tensor(row['anomaly_span'],dtype=torch.float32)*n).long()
        for start,end in intervals:
            gt[start:end]=1
        pred=torch.tensor(scores[name],dtype=torch.float32)
        targets.append(gt)
        predictions.append(pred)
        rows.append(dict(video=name,decoded_frames=media['decoded_frames'],feature_steps=n,
                         labeled_positive_steps=int(gt.sum()),first_sample_frame=4,
                         last_sample_frame=4+8*(n-1),score_min=float(pred.min()),score_max=float(pred.max()),
                         score_mean=float(pred.mean()),sha256=video['sha256'],feature_sha256=video['feature_sha256']))
    y=torch.cat(targets)
    p=torch.cat(predictions)
    roc=float(binary_auroc(p,y))
    ap=float(binary_average_precision(p,y))
    printed={k:v for k,v in re.findall(r'(?m)^\s*(AUC|AP):\s*(\d+(?:\.\d+)?)\s*$',(results/'eval.log').read_text())}
    if printed!={'AUC':f'{roc:.4f}','AP':f'{ap:.4f}'}:
        raise ValueError(f'Saved predictions yield {roc:.8f}/{ap:.8f}, author log {printed}')
    stats=dict(videos=len(anno), compressed_bytes=sum(row['compressed_bytes'] for row in verified.values()),
               video_bytes=sum(row['bytes'] for row in verified.values()),
               decoded_frames=sum(row['decoded_frames'] for row in verified.values()),
               feature_steps=len(p), positive_steps=int(y.sum()), blocks=len(predicted_rows),
               videos_over_512=sum(len(x)>512 for x in scores.values()),
               minimum_score=float(p.min()),maximum_score=float(p.max()),roc_auc=roc,ap=ap,
               official_output=printed,delta_percentage_points=100*roc-81.12,
               max_torch_allocated_mib=max(row['peak_cuda_allocated_bytes'] for row in predicted_rows)/2**20,
               max_torch_reserved_mib=max(row['peak_cuda_reserved_bytes'] for row in predicted_rows)/2**20,
               cuda_forward_seconds=sum(row['forward_s'] for row in predicted_rows),
               download_retry_events=len(failures), unresolved_videos=0)
    for file in ('predictions.jsonl','test-features.csv','eval.log','metrics.txt'):
        with (results/file).open('rb') as f:
            stats[file+'_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    with (results/'video-summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    body=json.dumps(stats,indent=2,allow_nan=False)+'\n'
    (results/'audit-summary.json').write_text(body,encoding='utf-8')
    print(body,flush=True)


if __name__=='__main__':
    main()
