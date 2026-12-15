"""Fetch official LPIPS/VGG weights once, before an expensive training run."""
import hashlib
import os
from pathlib import Path
import urllib.request


def download(url, target, digest_prefix=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if not digest_prefix or checksum(target).startswith(digest_prefix):
            return
        raise RuntimeError('Existing weight checksum mismatch: ' + target.name)
    temporary = target.with_suffix(target.suffix + '.partial')
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as stream:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                stream.write(block)
        if temporary.stat().st_size < 1000:
            raise RuntimeError('Incomplete weight download: ' + target.name)
        if digest_prefix and not checksum(temporary).startswith(digest_prefix):
            raise RuntimeError('Downloaded weight checksum mismatch: ' + target.name)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    import torch
    cache = Path(torch.hub.get_dir()) / 'checkpoints'
    download('https://download.pytorch.org/models/vgg16-397923af.pth', cache / 'vgg16-397923af.pth', '397923af')
    download('https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth',
             cache / 'lpips-vgg-v0.1.pth')
    print('Perceptual metric weights are available.')


if __name__ == '__main__':
    main()
