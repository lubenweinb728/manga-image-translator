"""Keep the original CLI and explain unavailable CUDA modes."""
import runpy
import signal
import sys

if any(arg.split('=', 1)[0] in ('--use-gpu', '--use-gpu-limited') for arg in sys.argv[1:]):
    sys.exit('This OpenVINO/CPU image does not support --use-gpu or --use-gpu-limited. Use --use-igpu, or omit it for CPU.')

def stop_during_startup(signum, frame):
    raise KeyboardInterrupt


try:
    for stop_signal in (signal.SIGINT, signal.SIGTERM):
        signal.signal(stop_signal, stop_during_startup)
    runpy.run_module('manga_translator', run_name='__main__', alter_sys=True)
except KeyboardInterrupt:
    print('\nTranslation cancelled by user.')
