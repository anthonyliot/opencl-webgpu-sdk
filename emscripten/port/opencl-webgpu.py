"""Adapter for Emscripten 7.0.5. CMake installs immutable archives before use."""
import hashlib
import json
from pathlib import Path

from tools import utils

deps = ['emdawnwebgpu']
OPTIONS = {'profile': 'production (default) or debug'}
_profile = 'production'
_sdk = Path(__file__).resolve().parents[1]


def show():
    return 'OpenCL-WebGPU (local exact AOT profiles, wasm32, Asyncify)'


def handle_options(options, error_handler):
    global _profile
    _profile = options['profile']
    if _profile not in ('debug', 'production'):
        error_handler('profile must be production or debug')


def process_args(ports):
    return ['-isystem', str(_sdk / 'include')]


def _digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def get(ports, settings, shared):
    manifest = json.loads((_sdk / 'sdk.json').read_text())
    for file, digest in manifest['driver'].items():
        if _digest(Path(utils.path_from_root(file))) != digest:
            utils.exit_with_error('OpenCL-WebGPU SDK mismatch: ' + file)
    if settings.MEMORY64 or settings.SHARED_MEMORY:
        utils.exit_with_error('OpenCL-WebGPU requires single-threaded wasm32')
    if settings.allowed_settings:
        return []
    if settings.ASYNCIFY != 1 or settings.MAIN_MODULE or settings.SIDE_MODULE:
        utils.exit_with_error('OpenCL-WebGPU requires Asyncify and static linking')
    # Match the driver that selects Emdawn's wasm32[-lto] cache directory.
    from tools.cmdline import options
    if options.lto and options.lto != 'full':
        utils.exit_with_error('OpenCL-WebGPU supports full LTO only')
    variant = _profile + ('-lto' if options.lto else '')
    info = manifest['archives'][variant]
    archive = _sdk / info['file']
    if _digest(archive) != info['sha256']:
        utils.exit_with_error('OpenCL-WebGPU archive mismatch: ' + variant)
    return [str(archive)]


def clear(ports, settings, shared):
    # No Emscripten cache entry. Never delete an installed SDK.
    pass
