"""C-track inference using the official LaGoVAD architecture and checkpoint."""
import argparse
from pathlib import Path
import time
import sys

import numpy as np
import torch
import yaml

from encoder import VideoTextEncoder

RAW = [
    'a person falling to the ground',
    'people physically fighting each other',
    'two vehicles colliding in a traffic accident',
    'visible flames in the scene',
    'an explosion with a sudden blast',
    'a crowd in a violent public disturbance',
]
ELABORATE = [
    'someone loses their balance and falls onto the floor',
    'two or more people are punching, kicking, or physically fighting',
    'a traffic accident where vehicles crash into each other',
    'an open fire with visible flames burning in the scene',
    'a sudden explosion accompanied by a blast, smoke or debris',
    'a chaotic public riot with a crowd involved in a violent disturbance',
]
NORMAL = 'ordinary activity in a surveillance video with no relevant anomaly'


def load_lago(source, clip):
    source = source.resolve()
    sys.path[:0] = [str(source / "src"), str(source)]
    from models.LaGoVAD import LaGoVADLightModel, LaGoVADModelConfig, LaGoVADTrainingConfig
    config = yaml.safe_load((source / 'ckpts/config.yaml').read_text())
    args = config['model']['init_args']
    visual = dict(args['model_config']['init_args'])
    visual['clip_name'] = str(clip)
    model = LaGoVADLightModel(LaGoVADModelConfig(**visual), LaGoVADTrainingConfig(**args['training_config']['init_args']))
    state = torch.load(source / 'ckpts/best.ckpt', map_location='cpu', weights_only=True)['state_dict']
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith('clip_text_model.model.') for k in missing):
        raise RuntimeError(f'Checkpoint mismatch: {missing!r}, {unexpected!r}')
    return model.eval()


@torch.inference_mode()
def score_chunk(model, video, query, alternate=None):
    batch = dict(v_feat=video[None], v_feat_l=torch.tensor([len(video)]))
    if alternate is None:
        alternate = ELABORATE[RAW.index(query)] if query in RAW else query
    vis, _ = model._temporal_encoding(batch['v_feat'], batch['v_feat_l'])
    def forward(prompts, return_branches=False):
        ids = model.tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors='pt')
        text = model.clip_text_model.model(input_ids=ids.input_ids, attention_mask=ids.attention_mask).pooler_output
        b, s = model._fuse_and_head(vis, text, batch['v_feat_l'])
        if return_branches:
            fused, _ = model.fusion(vis, text[None], batch['v_feat_l'])
            head = model.bin_head
            visual_logits = head.bin_head(vis.transpose(1, 2)).flatten()
            fused_logits = head.bin_fused_head(fused.transpose(1, 2)).flatten()
            weight = torch.sigmoid(head.adp_alpha * head.adp_weight).item()
            torch.testing.assert_close(b.flatten(), weight * visual_logits + (1-weight) * fused_logits)
            return b.flatten().numpy(), s[0].numpy(), visual_logits.numpy(), fused_logits.numpy()
        return b.flatten().numpy(), s[0].numpy()
    plain = forward([query])
    paired = forward([query, NORMAL])
    expanded = forward([query, alternate, NORMAL], return_branches=True)
    return plain, paired, expanded


def score(model, record, query, alternate=None):
    video = record['features']
    cap = model.model_config.bert_config.max_position_embeddings
    if len(video) <= cap:
        return score_chunk(model, video, query, alternate)
    overlap = 96
    usable = cap - 2 * overlap
    if usable <= 0:
        raise ValueError('检查点的位置上限过低，不能使用此分块配置。')
    pieces = []
    for start in range(0, len(video), usable):
        stop = min(start + usable, len(video))
        left = max(0, start - overlap)
        right = min(len(video), stop + overlap)
        groups = score_chunk(model, video[left:right], query, alternate)
        pieces.append(tuple(tuple(x[start-left:stop-left] for x in group) for group in groups))
    return tuple(tuple(np.concatenate(parts, axis=0) for parts in zip(*group)) for group in zip(*pieces))


def flatten_scores(groups):
    return {f'{name}_{kind}': value
            for name, group in zip(('official', 'paired', 'expanded'), groups)
            for kind, value in zip(('bin', 'sim', 'visual', 'fused'), group)}


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--clip', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--fast-cpu', action='store_true')
    return p


def main(args):
    from data import read_queries, model_query
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(7)
    model = load_lago(args.source, args.clip)
    print('Official checkpoint loaded', flush=True)
    encoder = VideoTextEncoder(torch.device('cpu'), 2, 48, str(args.clip),
                               image_size=128, fast_cpu=args.fast_cpu)
    start = time.monotonic()
    for split in ('train','test'):
        query = read_queries(args.root / split / 'queries.txt')
        for v, label in query.items():
            out = args.out / f'{v}.npz'
            if out.is_file():
                continue
            record = encoder.video(args.root / split / 'videos' / f'{v}.mp4', args.cache)
            groups = score(model, record, model_query(label, {}))
            staging = out.with_suffix('.partial.npz')
            np.savez_compressed(staging, centers=record['centers'], fps=record['fps'],
                                frame_count=record['frame_count'],
                                **flatten_scores(groups))
            staging.replace(out)
            print(v, len(record['centers']), round(time.monotonic()-start), flush=True)


if __name__ == '__main__':
    main(parser().parse_args())
