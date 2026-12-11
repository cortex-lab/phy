"""Verify actual prepared Carl products crop without timestamp/source counting."""
import hashlib,json,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from phy.apps.large_recording import correlogram_engine
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_projection import HistogramProjection,resolve_correlogram_crop
from phy.apps.large_recording.correlogram_store import read_prepared_grid
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
sys.path.insert(0, str(Path.cwd()))
from tools.benchmark_correlogram_interaction import clique
package,output=map(Path,sys.argv[1:]); assert not output.exists()
hint,catalog=read_prepared_grid(package,with_catalog=True)
stored=CorrelogramGrid(**{k:hint[k] for k in ('sample_rate','bin_size','window_size')})
ids=clique(catalog,16);cases=[];reads={'spike_inputs':0}
def forbidden(*a,**k):
 reads['spike_inputs']+=1
 raise AssertionError('Crop attempted full input counting')
with BoundedSession(package) as session,LiveSummaryEngine(package) as reader,patch.object(correlogram_engine,'source_batches',forbidden),patch.object(correlogram_engine,'timestamp_batches',forbidden):
 engine=CorrelogramEngine(reader);expressions=session.membership_snapshot(ids)
 for dedup in (False,True):
  for exclude in (False,True):
   base=engine.resolve(expressions,stored,dedup=dedup,exclude_auto=exclude,exclude_cross=exclude)
   assert all(v['status']=='full' for v in base.values())
   for width in (.0002,.0006,.001):
    for window in (.05,.025,.01):
     requested=CorrelogramGrid(stored.sample_rate,width,window)
     target=resolve_correlogram_crop(stored,requested);assert target is not None
     started=time.perf_counter()
     result=engine.resolve(expressions,target,dedup=dedup,exclude_auto=exclude,exclude_cross=exclude)
     seconds=time.perf_counter()-started
     projection=HistogramProjection.compatible(stored,target);digest=hashlib.sha256()
     for pair,value in result.items():
      assert value['status']=='full' and value['counts'].dtype==np.int64
      expected=projection.project(base[pair]['counts'],auto=pair[0]==pair[1])
      np.testing.assert_array_equal(value['counts'],expected)
      digest.update(value['counts'].tobytes())
     cases.append({'bin_size':width,'requested_window':window,'effective_window':target.window_size,'dedup':dedup,'exclude':exclude,'seconds':seconds,'products':len(result),'sha256':digest.hexdigest()})
report={'scope':'16 actual Carl engineering-copy units, covered prepared products, not B01. Independent small-data integer oracle is in projection tests.','cases':cases,'reads':reads}
output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'cases':len(cases),'reads':reads,'seconds_max':max(c['seconds'] for c in cases)}))
