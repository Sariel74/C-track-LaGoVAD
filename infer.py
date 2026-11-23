"""Use a selected experimental policy with the released LaGoVAD checkpoint."""
import argparse
import json
import math
from pathlib import Path

import torch

from benchmark import combine
from data import model_query, read_queries
from encoder import VideoTextEncoder
from lago import flatten_scores, load_lago, score
from metrics import decode, load_map, write_predictions


def main(a):
    if a.video:
        if not a.query:
            raise ValueError('单视频需提供 --query。')
        queries = {a.video.stem: a.query}
    else:
        queries = read_queries(a.data / 'queries.txt')
    translation = load_map(a.query_map)
    if a.query and a.model_query:
        translation[a.query] = a.model_query
    torch.set_num_threads(min(7, torch.get_num_threads()))
    config = json.loads(a.results.read_text(encoding='utf-8'))
    round_id = config['selected'] if a.round is None else a.round
    selected = next(row for row in config['trials'] if row['id'] == round_id)
    model = load_lago(a.source, a.clip)
    kind = selected['kind']
    gate_override = kind in ('gate25', 'gate50', 'gate75')
    if gate_override:
        weight = int(kind[-2:]) / 100
        with torch.no_grad():
            model.bin_head.adp_alpha.fill_(math.log(weight / (1-weight)) / model.bin_head.adp_weight)
    encoder = VideoTextEncoder(torch.device('cpu'), 2, 48, str(a.clip), image_size=128, fast_cpu=a.fast_cpu)
    predictions = {}
    for v, q in queries.items():
        path = a.video or a.data / 'videos' / f'{v}.mp4'
        record = encoder.video(path, a.cache)
        groups = score(model, record, model_query(q, translation), a.alternate)
        channels = flatten_scores(groups)
        curve = channels['expanded_bin'] if gate_override else combine(channels, kind, config['learned'])
        predictions[v, q] = decode(curve, record, selected['policy'])
        print(v, predictions[v, q] or '无区间', flush=True)
    write_predictions(a.out, predictions)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for field in ('source','clip','results','cache','out'):
        p.add_argument(f'--{field}', type=Path, required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--video', type=Path)
    inputs.add_argument('--data', type=Path)
    p.add_argument('--query')
    p.add_argument('--model-query')
    p.add_argument('--alternate', help='可选的第二条英文描述，只建议用于单视频')
    p.add_argument('--query-map', type=Path)
    p.add_argument('--round', type=int)
    p.add_argument('--fast-cpu', action='store_true')
    main(p.parse_args())
