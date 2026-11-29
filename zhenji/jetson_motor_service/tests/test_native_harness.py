from pathlib import Path
import os
import shutil
import subprocess


def test_standalone_c_harness(firmware,tmp_path):
    cc=os.environ.get('CC') or shutil.which('gcc') or 'C:/msys64/mingw64/bin/gcc.exe'
    env=dict(os.environ)
    if Path(cc).is_absolute():env['PATH']=str(Path(cc).parent)+os.pathsep+env.get('PATH','')
    executable=tmp_path/('harness.exe' if os.name=='nt' else 'harness')
    subprocess.run([cc,'-std=c99','-O2','-Wall','-Wextra','-Werror','-pedantic',
                    '-I'+str(firmware/'Core/Inc'),str(firmware/'Core/Src/closed_loop.c'),
                    str(firmware/'tests/closed_loop_test.c'),'-o',str(executable)],
                   env=env,check=True,capture_output=True,text=True,timeout=30)
    result=subprocess.run([str(executable)],env=env,check=True,capture_output=True,text=True,timeout=5)
    assert 'PASS' in result.stdout
