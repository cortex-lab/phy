import json,time,hashlib,resource,platform
from pathlib import Path
import numpy as np
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.summary_store import SummaryStore
from phy.apps.large_recording.refractory_store import _unit_batches
from phy.apps.large_recording.statistics import _excluded_positive_correlograms
package=Path('/tmp/phy-carl-rp-real-pkysoday/bounded')
storepath=Path('/tmp/phy-carl-rp-real-pkysoday/store')
paths=[package/'_phy_curation_manifest.json',package/'.phy/live-summary-store.json',storepath/'index.json',storepath/'data.bin']
def stamps():
 return {str(p):[getattr(p.stat(),k) for k in ['st_size','st_mtime_ns','st_ctime_ns']] for p in paths}
before=stamps();runs=[]
with LiveSummaryEngine(package) as source:
 def forbidden(*a,**kw): raise AssertionError('Benchmark must not open original source')
 source._open=source._unchanged=forbidden
 with SummaryStore(source) as store:
  counts={int(u):r['count'] for u,r in store.index['units'].items()}
  mid=min(counts,key=lambda u:abs(counts[u]-184000))
  for unit in [682,mid,550]:
   for rep in range(2):
    start=time.perf_counter();parts=list(_unit_batches(store,source,unit,100000,None));read=time.perf_counter()-start
    ticks=np.concatenate([b['spike_times.npy'] for b in parts]);start=time.perf_counter()
    result=_excluded_positive_correlograms(ticks,np.zeros(len(ticks),dtype=np.int64),1,30000,.00025,.1,0,False,False)
    kernel=time.perf_counter()-start
    runs.append({'unit':unit,'spikes':len(ticks),'repeat':rep,'verified_timestamp_read_seconds':read,'integer_legacy_grid_kernel_seconds':kernel,'timestamp_bytes':counts[unit]*store.dtype.itemsize,'result_sha256':hashlib.sha256(result.tobytes()).hexdigest()})
report={'scope':'Full-unit raw positive-lag ACG baseline on existing v2 timestamp rows using existing int64 NumPy shift kernel; not proposed new-grid/dedup/full-CCG implementation. Original source access explicitly forbidden. Unit hashes verified by consuming all batches before counting. Uncontrolled page cache; not cold-disk measurement.','source_revision':'e670a9a701fd881255e66f12d1572a3d4251a12b','package':str(package),'store':str(storepath),'python':platform.python_version(),'source_open_forbidden':True,'grid':'legacy .25ms floors to7 ticks at30kHz, positive201bins','runs':runs,'store_stats_unchanged':stamps()==before,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
p=Path('/tmp/phy-carl-investigation-indexed-baseline.json');p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
