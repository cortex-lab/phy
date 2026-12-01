import json, hashlib, platform, time, resource
from pathlib import Path
import numpy as np
from phy.apps.large_recording.statistics import window_correlograms
source=Path('/home/cyrille/GIT/IBL/phy-data/carl/aind-b1b0782a-b3ea-4f34-81d7-b3c6e36452b3/phy/experiment1_AmplifierData_recording1_group0')
names=['spike_times.npy','spike_clusters.npy','amplitudes.npy']
def stamps():
 return {n:[getattr((source/n).stat(),k) for k in ['st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns']] for n in names}
before=stamps()
arrays={n:np.load(source/n,mmap_mode='r').reshape(-1) for n in names}
start=100_000_000;stop=start+500_000
begin=time.perf_counter();ticks=np.array(arrays[names[0]][start:stop]);labels=np.array(arrays[names[1]][start:stop]);amps=np.array(arrays[names[2]][start:stop]);read_seconds=time.perf_counter()-begin
units,counts=np.unique(labels,return_counts=True);chosen=units[np.argsort(-counts,kind='stable')[:16]]
ends=np.searchsorted(ticks,ticks+1500,side='right')
nearby=int(np.sum(ends-np.arange(1,len(ticks)+1),dtype=np.int64))
selected=np.isin(labels,chosen)
windows=np.array([[int(ticks[0]),int(ticks[-1])+1]],dtype=np.int64)
runs=[]
for rep in range(3):
 begin=time.perf_counter();result=window_correlograms(ticks,labels,windows,chosen,30000,.00025,.1);elapsed=time.perf_counter()-begin
 runs.append({'repeat':rep,'seconds':elapsed,'result_sha256':hashlib.sha256(result.tobytes()).hexdigest()})
report={'scope':'Bounded real-export contiguous-slice baseline of EXISTING NumPy/phylib window_correlograms; not prototype of proposed full-recording prepared kernel, no scale extrapolation. Units selected by slice frequency, not template similarity. Slice boundaries truncate cross-boundary pairs.','source_revision':'e670a9a701fd881255e66f12d1572a3d4251a12b','source':str(source),'source_rows':len(arrays[names[0]]),'slice_rows':[start,stop],'input_sha256':{n:hashlib.sha256(a.tobytes()).hexdigest() for n,a in zip(names,[ticks,labels,amps])},'slice_read_seconds':read_seconds,'slice_elapsed_seconds':float((ticks[-1]-ticks[0])/30000),'distinct_units':len(units),'selected_units':chosen.tolist(),'selected_spikes':int(selected.sum()),'all_unit_pairs_within_50ms':nearby,'pairs_per_input_spike':nearby/len(ticks),'kernel_runs':runs,'histogram_shape':list(result.shape),'counts_dtype':str(result.dtype),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'python':platform.python_version(),'platform':platform.platform(),'os_cache':'uncontrolled, subsequent repeats warm; test process may overlap','source_stat_unchanged':stamps()==before,'source_stat_before':before,'legacy_grid_warning':'0.25ms floors to 7 ticks at30kHz; histogram has401 bins and differs from an exact0.25ms/+-50ms grid'}
p=Path('/tmp/phy-carl-investigation-baseline.json');p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['source_stat_before','input_sha256','scope']},indent=2))
