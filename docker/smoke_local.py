"""CLI smoke test with real weights, synthetic text and no paid translator.

Copy the default detector and 48px CTC weights into a disposable test container
before running this script. Nothing generated here enters the runtime image.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

with tempfile.TemporaryDirectory(prefix='manga-smoke-') as temporary:
    root = Path(temporary)
    source = root / 'imgs'
    source.mkdir()
    image = Image.new('RGB', (512, 256), 'white')
    ImageDraw.Draw(image).text((40, 80), 'HELLO WORLD', fill='black',
                               font=ImageFont.load_default(size=40))
    image.save(source / 'smoke.png')
    config = root / 'config.json'
    config.write_text(json.dumps({
        'detector': {'detector': 'default', 'detection_size': 512},
        'ocr': {'ocr': '48px_ctc'},
        'inpainter': {'inpainter': 'none'},
        'translator': {'translator': 'original', 'target_lang': 'CHS'},
        'render': {'renderer': 'none'},
    }))
    for mode in ('cpu', 'openvino-cpu'):
        output = root / mode
        command = [sys.executable, '-m', 'manga_translator', 'local',
                   '-i', str(source), '-o', str(output),
                   '--config-file=' + str(config), '--overwrite']
        if mode == 'openvino-cpu':
            command.append('--use-igpu')
        env = dict(os.environ, MANGA_OPENVINO_DEVICE='CPU', OMP_NUM_THREADS='2')
        subprocess.run(command, env=env, check=True, timeout=240)
        results = list(output.rglob('*.png'))
        assert results, f'{mode}: no output image'
        for result in results:
            with Image.open(result) as saved:
                assert saved.size == image.size
        print(f'{mode}: CLI image output verified', flush=True)
