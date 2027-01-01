"""Precompiled GPU kernels. Triton compiles every kernel on its first use on a machine, which makes the very first fit slow. The
package carries the compiled code of the kernels that common inputs need, one file per Triton version and GPU architecture
(_kernels/, made from this package's sources by tools/build_kernels.py).

A kernel is taken from the pack only when everything that decides its machine code agrees: Triton version, PyTorch version (major.minor),
GPU architecture, source text, argument types, compile-time constants and compiler options. In every other case, and when anything
about the pack fails, Triton compiles the kernel as usual, without a message. The files hold JSON and raw GPU binaries, no Python objects.

The pack is unpacked once into Triton's cache folder; later processes read the kernels from there."""
import functools
import hashlib
import json
import lzma
import os
import shutil
import tempfile

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_kernels')
MAGIC = b'AMK1'
used = {'pack': 0, 'compiled': 0}         # kernels of this process by origin


def versions():
    import torch
    import triton
    return triton.__version__, '.'.join(torch.__version__.split('.')[:2])


def file_name(triton_version, torch_version, arch):
    return f'triton-{triton_version}_torch-{torch_version}_sm{arch}.bin'


def kernel_key(src, options):
    """Name of a kernel in the pack: a hash of its source (with that of the functions it calls), argument types and constants, and of
    the compiler options (the path of a bitcode library that comes with Triton is left out)."""
    opts = sorted((k, str(v)) for k, v in options.items() if k != 'extern_libs')
    return hashlib.sha256(f'{src.name}|{src.hash()}|{opts}'.encode()).hexdigest()


def write(path, kernels):
    """kernels: {key: (metadata dict, binary)}."""
    index, blob = {}, b''
    for key, (meta, code) in sorted(kernels.items()):
        index[key] = [meta, len(blob), len(code)]; blob += code
    head = json.dumps(index, sort_keys=True).encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(MAGIC + lzma.compress(len(head).to_bytes(8, 'little') + head + blob, preset=9 | lzma.PRESET_EXTREME))


def read(path):
    """{key: (metadata dict, binary)} of a pack file."""
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] != MAGIC:
        raise ValueError('not a kernel pack')
    data = lzma.decompress(data[4:]); h = int.from_bytes(data[:8], 'little'); index = json.loads(data[8:8 + h]); blob = memoryview(data)[8 + h:]
    return {k: (meta, bytes(blob[a:a + m])) for k, (meta, a, m) in index.items() if len(k) == 64 and k.isalnum()}


def _unpack(path):
    """The folder with the unpacked kernels (<key>.json, <key>.cubin), made on first use on this machine."""
    with open(path, 'rb') as f:
        tag = hashlib.sha256(f.read()).hexdigest()[:16]
    root = os.environ.get('TRITON_CACHE_DIR') or os.path.join(os.path.expanduser('~'), '.triton', 'cache')
    folder = os.path.join(root, f'anchormap-{tag}')
    if not os.path.isdir(folder):
        os.makedirs(root, exist_ok=True)
        tmp = tempfile.mkdtemp(dir=root, prefix='anchormap-tmp-')
        try:
            for key, (meta, code) in read(path).items():
                with open(os.path.join(tmp, key + '.json'), 'w') as f:
                    json.dump(meta, f)
                with open(os.path.join(tmp, key + '.cubin'), 'wb') as f:
                    f.write(code)
            os.rename(tmp, folder)              # complete or not there at all
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            if not os.path.isdir(folder):       # (else another process was faster)
                raise
    return folder


@functools.lru_cache(maxsize=None)
def _folder(arch):
    """Folder of the kernels for this architecture under the installed versions, or None."""
    from triton.compiler.compiler import get_cache_invalidating_env_vars
    if get_cache_invalidating_env_vars():       # debugging options of Triton that change the generated code
        return None
    path = os.path.join(FOLDER, file_name(*versions(), arch))
    return _unpack(path) if os.path.isfile(path) else None


def _find(src, target, options):
    if target.backend != 'cuda':
        return None
    folder = _folder(target.arch)
    if folder is None:
        return None
    key = kernel_key(src, options); files = {f'{src.name}.{e}': os.path.join(folder, f'{key}.{e}') for e in ('json', 'cubin')}
    if not all(os.path.isfile(f) for f in files.values()):
        return None
    from triton.compiler import CompiledKernel
    return CompiledKernel(src, files, key)


def attach(fn):
    """Let the Triton function fn look into the pack before it compiles."""
    create = fn.device_caches.default_factory            # sets up the function for a device on its first call there

    def create_binder():
        made = create(); compile_ = fn.compile

        def compile(src, target=None, options=None):
            try:
                kernel = _find(src, target, options)
            except Exception:
                kernel = None
            used['compiled' if kernel is None else 'pack'] += 1
            return kernel if kernel is not None else compile_(src, target=target, options=options)
        fn.compile = compile
        return made
    fn.device_caches.default_factory = create_binder
