"""Measure bounded native-table publication on a disposable actual Carl copy."""
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from phylib.utils import connect, unconnect
from phy.apps.template.gui import TemplateController
from phy.gui.qt import QTimer, QApplication, create_app

generated = None
if sys.argv[1] == 'synthetic':
    import numpy as np
    from phy.apps.large_recording.prepare import prepare_large
    generated = tempfile.TemporaryDirectory(prefix='phy-followup-gui-synthetic-')
    source = Path(generated.name) / 'source'
    source.mkdir()
    count = 1055
    arrays = {
        'spike_times.npy': np.arange(count, dtype=np.int64),
        'spike_clusters.npy': np.arange(count, dtype=np.int32),
        'spike_templates.npy': np.arange(count, dtype=np.int32),
        'amplitudes.npy': np.ones(count, dtype=np.float32),
        'templates.npy': np.ones((count, 8, 3), dtype=np.float32),
        'channel_map.npy': np.arange(3, dtype=np.int32),
        'channel_positions.npy': np.array([[0, 0], [0, 10], [0, 20]]),
        'similar_templates.npy': np.random.default_rng(1428).random((count,count), dtype=np.float32),
    }
    np.fill_diagonal(arrays['similar_templates.npy'], 1)
    for name,array in arrays.items(): np.save(source/name,array)
    params = source/'params.py'
    params.write_text(f'sample_rate=30000.0\nnum_samples={count}\ndat_path=None\n')
    original = Path(generated.name)/'bounded'
    prepare_large(params,original,max_spikes=count,window_seconds=count/30000,
                  stratum_seconds=count/30000,bin_seconds=1)
else:
    original = Path(sys.argv[1])
output = Path(sys.argv[2])
assert not output.exists()
def hashes():
    return {str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest() for p in original.rglob('*') if p.is_file()}
before = hashes()
create_app()
report = {'scope': 'Actual finite Carl bounded engineering copy, no B01 timing claim. '
          'Native table/selection dispatch and publication; no scientific plot rendering.',
          'package': 'synthetic-1055-units' if generated else str(original), 'input_sha256': before, 'cases': []}
with tempfile.TemporaryDirectory(prefix='phy-followup-gui-') as name:
    package = Path(name) / 'bounded'
    shutil.copytree(original, package)
    controller = TemplateController(dir_path=package, config_dir=Path(name) / 'config',
                                    plugins=[], enable_threading=False)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    seeds = list(supervisor.clustering.cluster_ids[:13])
    report['units'] = len(supervisor.clustering.cluster_ids)
    report['bounded_spikes'] = len(controller.model.spike_templates)
    gui.show()
    supervisor.select([seeds[0]])
    supervisor.block()
    service = supervisor._similarity_worker
    original_set = supervisor.similarity_view._set_ranked_rows
    publication = []
    def set_rows(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original_set(*args, **kwargs)
        finally:
            publication.append(time.perf_counter() - start)
    supervisor.similarity_view._set_ranked_rows = set_rows
    dispatch = []
    @connect(event='select', sender=supervisor)
    def selected(sender, ids, **kwargs):
        dispatch.append(time.perf_counter())
    timer = QTimer()
    timer.setInterval(1)
    ticks = []
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    try:
        for count in (1, 13):
            for policy in ('cold', 'warm'):
                supervisor.select([])
                supervisor.block()
                # Wait for cancelled ownership to drain before changing cache instrumentation.
                while service._active is not None:
                    QApplication.processEvents()
                    time.sleep(0.001)
                if policy == 'cold':
                    service._cache._entries.clear()
                    service._cache.bytes = 0
                scans = service._cache.scans
                ticks.clear(); dispatch.clear(); publication.clear()
                timer.start()
                started = time.perf_counter()
                ticks.append(started)
                supervisor.select(seeds[:count])
                supervisor.cluster_view.debouncer.flush()
                returned = time.perf_counter()
                while supervisor._similarity_pending:
                    assert time.perf_counter() - started < 30
                    QApplication.processEvents()
                    time.sleep(0.001)
                QApplication.processEvents()
                ended = time.perf_counter()
                ticks.append(ended)
                timer.stop()
                assert publication and dispatch
                report['cases'].append({
                    'seeds': count, 'policy': policy,
                    'selection_call_seconds': returned - started,
                    'views_dispatch_seconds': dispatch[0] - started,
                    'until_rows_seconds': ended - started,
                    'row_publication_seconds': sum(publication),
                    'gui_heartbeat_max_gap_seconds': max(b-a for a,b in zip(ticks, ticks[1:])),
                    'membership_scans': service._cache.scans - scans,
                    'cache_index_bytes': service._cache.bytes,
                    'rows': len(supervisor.similarity_view.get_ids()),
                })
    finally:
        timer.stop()
        unconnect(selected)
        gui.close()
        controller.close()
assert before == hashes(), 'Original Carl bounded inputs changed'
report['input_sha256_unchanged'] = True
report['code_sha256'] = json.load(open('/tmp/phy-followup-source-pins.json'))
if generated:
    report['scope'] = 'Synthetic 1055-unit native GUI with 1055 spikes, random similarities and large candidate unions. Spike-scan scaling is measured separately in the 23.7M synthetic rank probe.'
    generated.cleanup()
output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('code_sha256','input_sha256')},indent=2))
