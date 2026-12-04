"""Separate-process RSS and build-time comparison, synthetic 100k records."""
import sys,time,json,subprocess,gc
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unified import UnifiedIndex,Weights
from lager_r11 import R11Index
from r11_scale import records
def main():
 cls=UnifiedIndex if sys.argv[1]=='r10' else R11Index;n=100000
 r=np.random.default_rng(16);a=r.normal(size=(n,384)).astype(np.float32);q=a[0].copy()
 rs=records(n);t=time.perf_counter();x=cls(rs,Weights(1,.15,0,0),vectors=a,encode_query=lambda _:q,view='concise');bt=time.perf_counter()-t
 del a,rs;gc.collect()
 import os,resource
 rss=int(subprocess.check_output(['ps','-o','rss=','-p',str(os.getpid())]).strip())*1024
 print(json.dumps({'version':sys.argv[1],'n':n,'build_s':bt,'rss_bytes':rss,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'note':'macOS RSS after gc; includes interpreter and allocator; synthetic repeated text.'}))
if __name__=='__main__':main()
