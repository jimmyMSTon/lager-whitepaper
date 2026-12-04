"""Build native core on the current machine. No third-party compiler downloads."""
from pathlib import Path
import os,platform,subprocess
root=Path(__file__).resolve().parent
suffix='.dylib' if platform.system()=='Darwin' else '.so'
target=root/('libr11'+suffix)
cc=os.environ.get('CC','cc')
flags=['-O3','-std=c11','-ffp-contract=off','-fPIC','-dynamiclib' if suffix=='.dylib' else '-shared']
if platform.machine() in ('arm64','aarch64'):
 flags+=['-march=armv8.2-a+dotprod'] if platform.system()=='Darwin' else []
subprocess.run([cc,*flags,str(root/'r11.c'),'-o',str(target),'-lm'],check=True)
print(target)
