"""Run inside the finished image; no model downloads or API keys required."""
import importlib.metadata as metadata
import json
import shutil
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from openvino import opset13 as ops
from rusty_manga_image_translator import Session

assert torch.version.cuda is None, torch.version.cuda
assert '+cpu' in torch.__version__, torch.__version__
packages = sorted(d.metadata['Name'] for d in metadata.distributions())
assert not [name for name in packages if name.lower().startswith('nvidia-')]
for pattern in ('*providers_cuda*', '*providers_tensorrt*', 'libcublas*', 'libcudart*'):
    assert not list(Path('/opt/venv').rglob(pattern)), pattern
Session(None)
assert shutil.which('gcc') is None
assert shutil.which('git') is None
assert ov.__version__.startswith('2026.2.1'), ov.__version__
core = ov.Core()
x = ops.parameter([1, 3], np.float32, name='x')
model = ov.Model([ops.add(x, ops.constant(np.ones((1, 3), np.float32)))], [x])
compiled = core.compile_model(model, 'CPU')
result = compiled([np.ones((1, 3), np.float32)])[0]
np.testing.assert_array_equal(result, np.full((1, 3), 2, np.float32))
print(json.dumps({'torch': torch.__version__, 'openvino': ov.__version__,
                  'devices': core.available_devices, 'cuda': torch.version.cuda,
                  'openvino_cpu_inference': 'passed'}, indent=2))
