import hashlib
import tempfile
from pathlib import Path

import torch

ENCODER = "openai/clip-vit-base-patch16"


class VideoTextEncoder:
    def __init__(self, device, sample_fps=4, batch_size=16, encoder_name=ENCODER, image_size=224, fast_cpu=False):
        from transformers import CLIPImageProcessor, CLIPModel

        self.device = device
        self.sample_fps = sample_fps
        self.batch_size = batch_size
        self.name = encoder_name
        self.image_size = image_size
        self.fast_cpu = fast_cpu and device.type == "cpu"
        self.model = CLIPModel.from_pretrained(encoder_name).to(device).eval()
        self.model.requires_grad_(False)
        self.image_processor = CLIPImageProcessor.from_pretrained(encoder_name)

    def _inputs(self, inputs):
        return {key: value.to(self.device) for key, value in inputs.items()}

    @torch.no_grad()
    def video(self, path, cache_dir):
        import av

        digest = hashlib.sha256()
        with path.open('rb') as video_file:
            for chunk in iter(lambda: video_file.read(1024 * 1024), b''):
                digest.update(chunk)
        digest.update(f'lago-v1:{self.sample_fps}:{self.name}:{self.image_size}:{self.fast_cpu}'.encode())
        cache = Path(cache_dir) / f'{digest.hexdigest()}.pt'
        if cache.is_file():
            return torch.load(cache, map_location='cpu', weights_only=True)

        centers, embeddings, images = [], [], []

        def flush():
            inputs = self.image_processor(
                images=images, return_tensors='pt', size={'shortest_edge': self.image_size},
                crop_size={'height': self.image_size, 'width': self.image_size},
            )
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=self.fast_cpu):
                output = self.model.get_image_features(
                    **self._inputs(inputs), interpolate_pos_encoding=self.image_size != 224,
                )
            features = output if isinstance(output, torch.Tensor) else output.pooler_output
            embeddings.append(features.float().cpu())
            images.clear()

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.base_rate or 0)
            if fps <= 0:
                raise ValueError(f'无法读取有效帧率：{path}')
            step = max(1.0, fps / self.sample_fps)
            next_frame = 0.0
            frame_count = 0
            for index, frame in enumerate(container.decode(stream)):
                frame_count = index + 1
                if index < round(next_frame):
                    continue
                centers.append(index)
                images.append(frame.to_image())
                next_frame += step
                if len(images) == self.batch_size:
                    flush()
            if frame_count and centers[-1] != frame_count - 1:
                centers.append(frame_count - 1)
                images.append(frame.to_image())
            if images:
                flush()
        if not frame_count:
            raise ValueError(f'无法解码视频帧：{path}')
        record = dict(features=torch.cat(embeddings), centers=centers, frame_count=frame_count, fps=fps)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as staging:
            temporary = Path(staging.name)
        try:
            torch.save(record, temporary)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
        return record
