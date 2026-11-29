from pathlib import Path
import os
import shutil
import sys
import pytest

SERVICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE))


@pytest.fixture(scope='session')
def firmware():
    return Path(os.environ.get('CLOSED_LOOP_FIRMWARE',
        str(SERVICE.parents[2]/'zhenji/zhenji_dog/DOG_0.1A'))).resolve()


@pytest.fixture(scope='session')
def library(firmware, tmp_path_factory):
    from closed_loop.native import build_library
    compiler = os.environ.get('CC') or shutil.which('gcc')
    if not compiler and Path('C:/msys64/mingw64/bin/gcc.exe').exists():
        compiler = 'C:/msys64/mingw64/bin/gcc.exe'
    if not compiler:
        pytest.fail('C host compiler required; no simulated Python substitute for firmware tests')
    return build_library(firmware, tmp_path_factory.mktemp('native') /
                         ('closed_loop.dll' if os.name=='nt' else 'closed_loop.so'), compiler)
