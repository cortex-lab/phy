"""Run the same prepared query/render probe with only the old view class injected."""
import hashlib,json,runpy,subprocess,sys,types
from pathlib import Path
import phy.apps.large_recording.views as current
source=subprocess.check_output(['git','show','44fc19dd:phy/apps/large_recording/views.py'])
name='phy.apps.large_recording._baseline_display'
module=types.ModuleType(name);module.__package__='phy.apps.large_recording';sys.modules[name]=module
exec(compile(source,'44fc19dd/views.py','exec'),module.__dict__)
current.SampledCorrelogramView=module.SampledCorrelogramView
args=sys.argv[1:];output=Path(args[1]);sys.argv=['tools/benchmark_correlogram_queries.py',*args]
runpy.run_path('tools/benchmark_correlogram_queries.py',run_name='__main__')
report=json.loads(output.read_text());report['injected_view_baseline']={'revision':'44fc19dd','sha256':hashlib.sha256(source).hexdigest(),'scope':'Only the view module is replaced; engine and benchmark source use the final implementation.'}
output.write_text(json.dumps(report,indent=2)+'\n')
