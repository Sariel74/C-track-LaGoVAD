"""Verify each saved feature sequence against the author's sampling indices."""
import json
from pathlib import Path
from time import perf_counter
import argparse

import numpy as np

from diagnostic_run import ROOT
from src.utils.video_loader import VideoLoader


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=json.loads((args.data/'other_datasets/ucf_test_anno.json').read_bytes())
    with args.output.open('x',encoding='utf-8') as output:
        for row in rows:
            video=args.data/row['video_path']
            t0=perf_counter()
            loader=iter(VideoLoader(str(video),batch_size=256,interval=8,augmentation='no_center_crop'))
            native_frames=len(loader._vr)
            effective=min(loader._get_num_frames(str(video)),native_frames)
            ids=loader._sampled_frms[0]
            feature=np.load(args.data/row['path'],mmap_mode='r',allow_pickle=False)
            if (not np.array_equal(ids,np.arange(4,effective,8)) or feature.shape!=(len(ids),512)
                    or feature.dtype!=np.float16 or not np.isfinite(feature).all()):
                raise ValueError(f'Author feature and frame index mismatch: {video.name}')
            pts=np.asarray(loader._vr.get_frame_timestamp(ids.tolist()))
            if (pts.shape!=(len(ids),2) or not np.isfinite(pts).all() or np.any(pts[:,0]>=pts[:,1])
                    or np.any(np.diff(pts[:,0])<=0)):
                raise ValueError(f'Unexpected sampled presentation timestamps: {video.name}')
            entry={'video':video.stem,'decord_frames':native_frames,'effective_frames':effective,
                   'fps':loader._vr.get_avg_fps(),'indices':ids.tolist(),'pts_seconds':pts.tolist(),
                   'seconds':perf_counter()-t0}
            output.write(json.dumps(entry,allow_nan=False,separators=(',',':'))+'\n')
            output.flush()
    print('ALIGNED_VIDEOS',len(rows),flush=True)


if __name__=='__main__':
    main()
