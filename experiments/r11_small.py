"""Small uniform-cost query regression, 31 alternating runs."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unified import UnifiedIndex,Weights
from lager_r11 import R11Index
from r11_scale import records,bench
n=10000
x=UnifiedIndex(records(n),Weights(0,1,0,0),view='concise')
p=R11Index.__new__(R11Index);p.__dict__.update(x.__dict__);p.prepare()
rows=[bench(x,p,name,q,dict(budget=4096),31) for name,q in [('local','zephyr calibration'),('broad','catalog')]]
Path(__file__).with_name('r11_small_results.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows))
