"""Pinned DA2 training-view priors with the official image and quantization path."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.initialization_io import save, sha

MODEL_SPEC = ROOT.parent/'configs/da2_model.json'


def validate(cache, source=None, resolution=None):
    cache = Path(cache)
    report = json.loads((cache/'complete.json').read_text())
    if report.get('test_images_inferred') is not False:
        raise ValueError('Mono cache must contain only training images')
    model = json.loads(MODEL_SPEC.read_text())
    if (report['model_revision'] != model['revision']
            or report['model_sha256'] != model['files']['model.safetensors']['sha256']
            or (resolution is not None and report['resolution'] != resolution)):
        raise ValueError('Mono cache uses a different model or input resolution')
    for name, digest in report['files_sha256'].items():
        if Path(name).name != name or sha(cache/name) != digest:
            raise ValueError('Mono cache changed: '+name)
    expected = set(report['train_views'])
    required = {name + suffix for name in expected for suffix in ('.png', '.npy')}
    if set(report['files_sha256']) != required or {p.name for p in cache.glob('*.png')} != {
            name + '.png' for name in expected}:
        raise ValueError('Unexpected Mono views')
    if source is not None:
        source = Path(source)
        split = json.loads((source/'split.json').read_text())
        if split['train'] != report['train_views'] or sha(source/'split.json') != report['split_sha256']:
            raise ValueError('Mono split changed')
        for name, digest in report['training_rgb_sha256'].items():
            if sha(source/'images'/name) != digest:
                raise ValueError('Mono RGB changed: '+name)
    return report


def load_training_priors(cache, cameras):
    import numpy as np
    import imageio.v3 as iio
    import torch
    cache = Path(cache)
    report = validate(cache)
    if {camera.image_name for camera in cameras} != set(report['train_views']):
        raise ValueError('Mono cache camera coverage differs')
    for camera in cameras:
        indices = iio.imread(cache/(camera.image_name+'.png')).astype(np.int64)
        codebook = np.load(cache/(camera.image_name+'.npy'), allow_pickle=False)
        camera.depthanythingv2 = torch.from_numpy(codebook[indices])


def prepare(source, output, resolution, weights):
    import numpy as np
    from PIL import Image
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    source, output = Path(source), Path(output)
    if (output/'complete.json').exists():
        return validate(output, source, resolution)
    metadata = json.loads(MODEL_SPEC.read_text())
    for name, row in metadata['files'].items():
        if sha(weights/name) != row['sha256']:
            raise ValueError('DA2 model changed')
    split = json.loads((source/'split.json').read_text())
    rgb = {p.stem:p for p in (source/'images').iterdir()}
    output.mkdir(parents=True, exist_ok=True)
    processor = AutoImageProcessor.from_pretrained(str(weights), local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(str(weights), local_files_only=True).cuda().eval()
    import imageio.v2 as iio
    torch.set_num_threads(4)
    for index, name in enumerate(split['train']):
        with Image.open(rgb[name]) as frame:
            size = tuple(round(value/resolution) for value in frame.size)
            pixels = np.array(frame.resize(size))
        image = (torch.from_numpy(pixels).float()/255.).permute(2, 0, 1)[:3].cuda()
        with torch.no_grad():
            inputs = processor(images=image, return_tensors='pt', do_rescale=False)
            depth = model(**{k:v.cuda() for k,v in inputs.items()}).predicted_depth.squeeze()
            quantiles = torch.linspace(0, 1, 65536).to(depth.device)
            codebook = depth.quantile(quantiles, interpolation="nearest")
            upper = torch.searchsorted(codebook, depth, right=True).clamp(max=65535)
            lower = (upper - 1).clamp(min=0)
            use_lower = (depth - codebook[lower]).abs() < (depth - codebook[upper]).abs()
            index = torch.where(use_lower, lower, upper)
            iio.imwrite(output / f"{name}.png", index.cpu().numpy().astype(np.uint16))
            np.save(output / f"{name}.npy", codebook.cpu().numpy().astype(np.float32))
        print('DA2',index+1,'/',len(split['train']),flush=True)
        save(output/'status.json', dict(processed_views=index+1, expected=len(split['train'])))
    report = dict(model_revision=metadata['revision'], resolution=resolution,
        model_sha256=metadata['files']['model.safetensors']['sha256'], train_views=split['train'],
        split_sha256=sha(source/'split.json'), test_images_inferred=False,
        training_rgb_sha256={rgb[name].name:sha(rgb[name]) for name in split['train']},
        official_quantization='65536 CUDA quantiles nearest; PNG indices plus FP32 codebook',
        files_sha256={p.name:sha(p) for p in output.iterdir() if p.suffix in ['.png','.npy']})
    save(output/'complete.json', report)
    return validate(output, source, resolution)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', type=int, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output, args.resolution, args.weights)
