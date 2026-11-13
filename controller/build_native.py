"""Build the optional distance wrapper with `python -m controller.build_native`."""
from pathlib import Path
import shutil
import subprocess
import sys
import re
from tempfile import TemporaryDirectory
import mujoco


def main():
    source = Path(__file__).with_name('_distance_batch.c')
    compiler = shutil.which('clang') or shutil.which('cc')
    if compiler is None:
        raise SystemExit('Install Clang or a C compiler to build native distance batching.')
    if sys.platform == 'win32':
        output = source.with_suffix('.dll')
        options = ['-shared', '-nostdlib', '-fuse-ld=lld', '-Wl,/noentry']
    else:
        output = source.with_suffix('.so')
        options = ['-shared', '-fPIC']
    header = next((Path(mujoco.__file__).parent/'include').rglob('mujoco.h'))
    version = int(re.search(r'#define mjVERSION_HEADER\s+(\d+)', header.read_text())[1])
    if version != mujoco.mj_version():
        raise SystemExit('MuJoCo headers and runtime version differ.')
    # Failed builds retain the working library; auxiliary linker files stay temporary.
    with TemporaryDirectory(prefix='.native-build-', dir=source.parent) as temporary:
        built = Path(temporary)/output.name
        subprocess.run([compiler, *options, '-O2', '-ffreestanding', '-fno-builtin',
            '-I', str(header.parent.parent), f'-DMJ_HEADER_VERSION={version}',
            str(source), '-o', str(built)], check=True)
        built.replace(output)
    print(output)


if __name__ == '__main__':
    main()
