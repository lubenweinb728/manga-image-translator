"""Prune only build/test assets and optional NVIDIA execution providers.

Executed in the builder, before copying the environment into the final layer.
ONNX Runtime loads GPU providers dynamically; CPU inference retains its shared
provider and core library. Runtime smoke tests verify the Rust binding too.
"""
from pathlib import Path
import shutil

root = Path('/opt/venv').resolve()
removed = 0

def remove(path):
    global removed
    assert path.resolve().is_relative_to(root)
    if path.is_dir():
        removed += sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
        shutil.rmtree(path)
    elif path.is_file():
        removed += path.stat().st_size
        path.unlink()

for path in list(root.rglob('*')):
    if path.exists() and path.is_dir() and path.name in ('__pycache__', 'tests'):
        remove(path)
for pattern in ('libonnxruntime_providers_cuda*', 'libonnxruntime_providers_tensorrt*',
                'libcublas*', 'libcudart*', 'libnvrtc*'):
    for path in root.rglob(pattern):
        print('Removing optional NVIDIA library:', path.name)
        remove(path)
for pattern in ('lib/python*/site-packages/torch/include',
                'lib/python*/site-packages/torch/share/cmake'):
    for path in root.glob(pattern):
        remove(path)
print(f'Pruned {removed / 1024**2:.1f} MiB before final image copy')
