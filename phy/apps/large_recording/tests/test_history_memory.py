"""Admission must precede decoding, graph expansion and row-index allocation."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from phy.apps.large_recording._immutable import freeze, retained_bytes
from phy.apps.large_recording.history_memory import (
    BASE_BYTES,
    WORKING_BYTES,
    admission,
    canonicalize_history_strings,
    encoded_size,
    object_admission,
    wire_admission,
)
from phy.apps.large_recording.history_restore import node_slots
from phy.apps.large_recording.history_tables import hydrate
from phy.apps.large_recording.history_v2 import descendants


def catalog(width=8, depth=4):
    atoms = {str(i): {'parent': None, 'children': []} for i in range(width)}
    nodes = {'leaf': {'parts': None, 'atoms': list(atoms)}}
    # Distinct but overlapping parents are deliberately invalid. Their expanded
    # multiplicities must be refused BEFORE semantic overlap validation.
    for i in range(depth):
        previous = list(nodes)[-1]
        nodes[f'alias{i}'] = {'parts': [previous], 'atoms': []}
        nodes[f'merge{i}'] = {'parts': [previous, f'alias{i}'], 'atoms': []}
    return {'atoms': atoms, 'nodes': nodes, 'frontier': list(atoms)}


def test_exact_under_over_admission_boundary():
    c = catalog()
    required = admission(c)
    assert admission(c, required) == required
    with pytest.raises(ValueError, match='admission'):
        admission(c, required - 1)
    assert c == catalog()  # No mutation or loss of ancestry on refusal.


def test_history_string_canonicalization_preserves_hash_wire_and_multiplicity():
    from phy.apps.large_recording.source import hash_json

    value = catalog(width=8, depth=4)
    repeated = ''.join(('a long repeated history decision string ', 'with metadata'))
    for atom in value['atoms'].values():
        atom['description'] = ''.join((repeated, ''))
    before_hash = hash_json(value)
    before_wire = encoded_size(value)
    before = admission(value)
    before_memberships = before - object_admission(value)

    canonicalize_history_strings(value)

    assert hash_json(value) == before_hash
    assert encoded_size(value) == before_wire
    assert admission(value) - object_admission(value) == before_memberships
    descriptions = [atom['description'] for atom in value['atoms'].values()]
    assert all(text is descriptions[0] for text in descriptions)
    frozen = freeze(value)
    assert all(atom['description'] is descriptions[0] for atom in frozen['atoms'].values())
    assert admission(value) < before


def test_history_string_pool_growth_is_admitted_before_insertion():
    import sys

    value = catalog(width=2, depth=1)
    for atom in value['atoms'].values():
        atom['description'] = ''.join(('distinct', atom['parent'] or 'root'))
    before = [atom['description'] for atom in value['atoms'].values()]
    limit = BASE_BYTES + retained_bytes(value) + 4 * sys.getsizeof({}) + 255
    with pytest.raises(ValueError, match='admission'):
        canonicalize_history_strings(value, memory_bytes=limit)
    assert all(
        atom['description'] is original
        for atom, original in zip(value['atoms'].values(), before, strict=True)
    )


def test_exponential_dag_refused_before_any_compiled_sets(monkeypatch):
    c = catalog(depth=30)
    before = copy.deepcopy(c)
    # Wire metadata is tiny; expanded membership is independently enormous.
    assert wire_admission(encoded_size(c)) < WORKING_BYTES
    import phy.apps.large_recording.history_restore as restore

    def no_compile(*args):
        pytest.fail('descendant compilation began before admission')

    monkeypatch.setattr(restore, '_descendants', no_compile)
    with pytest.raises(ValueError, match='admission'):
        node_slots(c)
    with pytest.raises(ValueError, match='admission'):
        descendants(c)
    assert c == before


def test_all_pages_admitted_before_first_read(tmp_path, monkeypatch):
    raw = json.dumps(['x' * 1000]).encode()
    entry = {
        'file': 'atoms-000000.bin',
        'size': len(raw),
        'sha256': hashlib.sha256(raw).hexdigest(),
    }
    header = {'_tables': {'atoms': [entry]}}
    minimum = WORKING_BYTES
    # The complete decoder has a separate conservative structural input model.
    (tmp_path / entry['file']).write_bytes(raw)
    with pytest.raises(ValueError, match='admission'):
        hydrate(tmp_path, copy.deepcopy(header), memory_bytes=1)
    assert hydrate(tmp_path, copy.deepcopy(header), memory_bytes=minimum)['atoms'] == ['x' * 1000]
    # A huge last table must refuse without opening even the small first page.
    header['_tables']['nodes'] = [dict(entry, file=f'nodes-{i:06d}.bin') for i in range(20000)]

    def no_read(*args, **kwargs):
        pytest.fail('opened a page before total input admission')

    monkeypatch.setattr(Path, 'open', no_read)
    with pytest.raises(ValueError, match='budget'):
        hydrate(tmp_path, header)


def test_metadata_and_working_caps_are_separate(tmp_path):
    header = {'_tables': {}}
    with pytest.raises(ValueError, match='metadata input'):
        hydrate(tmp_path, header, metadata_bytes=1, memory_bytes=WORKING_BYTES * 2)
    with pytest.raises(ValueError, match='admission'):
        hydrate(tmp_path, header, metadata_bytes=WORKING_BYTES, memory_bytes=1)


def test_validation_has_no_catalog_deepcopy(monkeypatch):
    from phy.apps.large_recording.curation import _digest
    from phy.apps.large_recording.history_v2 import validate
    from phy.apps.large_recording.source import hash_json

    c = {
        'version': 2,
        'dtype': 'uint16',
        'coordinate_identity': 'coordinates',
        'revision': 'revision',
        'n_rows': 1,
        'journal': [],
        'journal_sha256': _digest([]),
        'rounds': [],
        'atoms': {'a': {'parent': None, 'children': []}},
        'frontier': ['a'],
        'counts': [1],
        'nodes': {
            'n': {
                'unit': 0,
                'birth_unit': 0,
                'index': -2,
                'parts': None,
                'atoms': ['a'],
                'count': 1,
            }
        },
        'roots': {'0': 'n'},
        'frames': {
            'file': '_phy_parent_history/frames.idx',
            'record_bytes': 96,
            'count': 1,
            'rows': 1,
            'payload_bytes': 0,
        },
        'payload_bytes': 0,
    }
    c['binding'] = hash_json(c)
    required = admission(c)

    def no_copy(*args, **kwargs):
        pytest.fail('validation copied catalog')

    monkeypatch.setattr(copy, 'deepcopy', no_copy)
    assert validate(c, 'coordinates', 'revision', 1, memory_bytes=required) is c
    with pytest.raises(ValueError, match='admission'):
        validate(c, 'coordinates', 'revision', 1, memory_bytes=required - 1)
    assert 'binding' in c


def test_huge_gather_slice_refused_before_index_allocation(monkeypatch):
    import numpy as np

    from phy.apps.large_recording.history_frames import HistoryReader

    reader = HistoryReader.__new__(HistoryReader)
    reader.shape = (10**12,)
    reader.fixed_bytes, reader.frame_work, reader.memory_bytes = 1024, 1024, WORKING_BYTES

    def no_array(*args, **kwargs):
        pytest.fail('allocated row indices before admission')

    monkeypatch.setattr(np, 'arange', no_array)
    monkeypatch.setattr(np, 'asarray', no_array)
    with pytest.raises(ValueError, match='admission'):
        reader[::2]
    with pytest.raises(ValueError, match='admission'):
        reader.gather(range(10**12))


def test_catalog_and_selected_manifest_refuse_before_json_decode(tmp_path, monkeypatch):
    monkeypatch.setenv('PHY_MANIFEST_MEMORY_BYTES', str(WORKING_BYTES))
    from phy.apps.large_recording.curation import MANIFEST, BoundedSession
    from phy.apps.large_recording.parent_history import load_full

    (tmp_path / '_phy_parent_history').mkdir()
    (tmp_path / '_phy_parent_history/catalog.json').write_bytes(b'[' + b'{},' * 600000 + b'{}]')
    (tmp_path / MANIFEST).write_bytes(b'[' + b'{},' * 600000 + b'{}]')

    def no_decode(*args, **kwargs):
        pytest.fail('JSON decoded before input admission')

    monkeypatch.setattr(json, 'loads', no_decode)
    monkeypatch.setattr(json, 'load', no_decode)
    with pytest.raises(ValueError, match='admission'):
        load_full(tmp_path, 'identity', 'revision', 1)
    session = BoundedSession.__new__(BoundedSession)
    with pytest.raises(ValueError, match='admission'):
        session._initialize(tmp_path)


def test_decoded_catalog_and_compilation_peak_below_conservative_model():
    import tracemalloc

    raw = json.dumps(catalog(width=32, depth=5))
    tracemalloc.start()
    try:
        decoded = json.loads(raw)
        required = admission(decoded)
        memberships = node_slots(decoded)
        assert len(memberships['merge4']) == 32
        _, peak = tracemalloc.get_traced_memory()
        assert peak < required < WORKING_BYTES
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('feed_rows', [20000, 100000])
def test_frames_coalesce_across_input_batches(tmp_path, feed_rows):
    import numpy as np

    from phy.apps.large_recording.history_frames import (
        FRAME_ROWS,
        PACK,
        BufferedFrames,
        FrameWriter,
        HistoryReader,
    )
    from phy.apps.large_recording.source import hash_file

    rows = FRAME_ROWS * 2 + 17
    values = (np.arange(rows) % 11).astype(np.uint32)
    anchors = {
        'spike_clusters.npy': np.zeros(rows, dtype=np.int64),
        'spike_templates.npy': np.arange(rows, dtype=np.int64) % 7,
    }
    for name, array in anchors.items():
        np.save(tmp_path / name, array)
    (tmp_path / PACK).parent.mkdir()
    writer = BufferedFrames(
        FrameWriter(
            tmp_path / PACK,
            max_bytes=1024**2,
            metadata_reserve=0,
            memory_bytes=WORKING_BYTES,
        )
    )
    for start in range(0, rows, feed_rows):
        stop = min(start + feed_rows, rows)
        writer.write(values[start:stop], {k: v[start:stop] for k, v in anchors.items()})
    writer.finish()
    assert writer.frames['count'] == 3
    catalog = {
        'n_rows': rows,
        'dtype': 'uint16',
        'frontier': list(range(11)),
        'frames': writer.frames,
        'payload_bytes': (tmp_path / PACK).stat().st_size,
        'anchors': {name: hash_file(tmp_path / name) for name in anchors},
    }
    with HistoryReader(tmp_path, catalog) as reader:
        np.testing.assert_array_equal(reader.read(0, rows), values)


def test_manifest_structural_admission_and_available_memory(tmp_path, monkeypatch):
    from phy.apps.large_recording import automatic_preparation
    from phy.apps.large_recording.history_memory import (
        MANIFEST_MEMORY_BYTES,
        manifest_admission,
        manifest_memory_budget,
        read_manifest,
    )

    monkeypatch.delenv('PHY_MANIFEST_MEMORY_BYTES', raising=False)
    monkeypatch.setattr(automatic_preparation, 'available_resources', lambda: (1, 8 * 1024**3))
    assert manifest_memory_budget() == MANIFEST_MEMORY_BYTES
    assert WORKING_BYTES == 64 * 1024**2
    sparse = json.dumps({'text': 'a' * 200000}).encode()
    dense = b'[' + b'{},' * 50000 + b'{}]'
    assert len(dense) < len(sparse)
    assert manifest_admission(dense) > manifest_admission(sparse)
    required = manifest_admission(dense)
    path = tmp_path / 'manifest.json'
    path.write_bytes(dense)
    assert len(read_manifest(path, required)) == 50001
    with pytest.raises(ValueError, match='admission'):
        read_manifest(path, required - 1)
    with pytest.raises(ValueError, match='metadata input'):
        read_manifest(path, required * 2, metadata_bytes=len(dense) - 1)
    monkeypatch.setattr(automatic_preparation, 'available_resources', lambda: (1, required * 2))
    with pytest.raises(ValueError, match='admission'):
        read_manifest(path, required * 10)
    monkeypatch.setattr(automatic_preparation, 'available_resources', lambda: (1, None))
    monkeypatch.setenv('PHY_MANIFEST_MEMORY_BYTES', str(required))
    assert manifest_memory_budget() == required
    monkeypatch.setenv('PHY_MANIFEST_MEMORY_BYTES', 'invalid')
    with pytest.raises(ValueError, match='positive byte limit'):
        read_manifest(path)


def test_manifest_rejects_malformed_and_changed_input(tmp_path, monkeypatch):
    import os

    from phy.apps.large_recording.history_memory import read_manifest

    path = tmp_path / 'manifest.json'
    path.write_bytes(b'{"a":}')
    with pytest.raises(ValueError):
        read_manifest(path)
    path.write_bytes(b'{"a":1}')
    original_stat = path.stat()
    original_open = Path.open

    class ChangedStream:
        def __enter__(self):
            self.stream = original_open(path, 'rb')
            return self

        def __exit__(self, *args):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, size):
            raw = self.stream.read(size)
            with original_open(path, 'wb') as changed:
                changed.write(b'{"a":2}')
            # A same-size write can retain coarse Windows timestamps. Force an
            # observable epoch change rather than relying on write granularity.
            os.utime(
                path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns + 2_000_000_000)
            )
            return raw

    monkeypatch.setattr(
        Path,
        'open',
        lambda target, *args, **kwargs: (
            ChangedStream() if target == path else original_open(target, *args, **kwargs)
        ),
    )
    with pytest.raises(ValueError, match='changed during input admission'):
        read_manifest(path)


def test_manifest_descriptor_and_path_epochs_can_differ(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from phy.apps.large_recording import history_memory

    path = tmp_path / 'manifest.json'
    path.write_text('{"a": 1}')
    actual = path.stat()
    descriptor = SimpleNamespace(
        st_dev=actual.st_dev,
        st_ino=actual.st_ino + 1,
        st_size=actual.st_size,
        st_mtime_ns=actual.st_mtime_ns,
        st_ctime_ns=actual.st_ctime_ns + 1,
    )
    monkeypatch.setattr(history_memory.os, 'fstat', lambda fd: descriptor)
    assert history_memory.read_manifest(path) == {'a': 1}


def legacy_json_charge(raw):
    """Independent frozen pre-optimization scanner, including malformed tokens."""
    charge = BASE_BYTES + len(raw) * (2 if raw.isascii() else 5)
    i = 0
    while i < len(raw):
        char = raw[i]
        if char == 34:
            start = i
            i += 1
            while i < len(raw) and raw[i] != 34:
                i += 2 if raw[i] == 92 else 1
            charge += 144 + (i - start) * 4
        elif char in (91, 123):
            charge += 144
        elif char == 58:
            charge += 192
        elif char == 44:
            charge += 16
        elif char not in (9, 10, 13, 32, 93, 125):
            start = i
            while i + 1 < len(raw) and raw[i + 1] not in (9, 10, 13, 32, 44, 58, 93, 125):
                i += 1
            charge += 80 + (i - start + 1) * 4
        i += 1
    return charge


@pytest.mark.parametrize(
    'raw',
    [
        b'',
        b' \t\r\n',
        b'{"a": [1, -2.35e+120, null, true, false]}',
        b'"escape\\\\text\\"tail"',
        b'"\\uD83D\\uDE00\\u0000"',
        '"λ本U0001f600"'.encode(),
        b'"unterminated',
        b'"trailing\\',
        b'"bad\\u00"',
        b'[01, +Infinity, NaN, 1e, ]garbage',
        b'abc"next"[{}:]',
        b'"' + b'\\u0000' * 10000 + b'"',
        b'[' * 2048 + b'0' + b']' * 2048,
        b'1234567890' * 10000,
        b'"' + b'x' * 100000 + b'"',
        b'\xff\xfe',
    ],
    ids=[
        'empty',
        'whitespace',
        'primitives',
        'escaped-string',
        'escaped-unicode',
        'utf8',
        'unterminated',
        'truncated-escape',
        'invalid-unicode',
        'malformed-scalars',
        'malformed-adjacency',
        'many-escapes',
        'deep-nesting',
        'huge-number',
        'huge-string',
        'invalid-utf8',
    ],
)
def test_fast_scanner_preserves_exact_charge_for_valid_and_malformed_inputs(raw):
    from phy.apps.large_recording.history_memory import json_admission

    expected = legacy_json_charge(raw)
    assert json_admission(raw, expected) == expected
    assert json_admission(raw, expected + 123, reserved=123) == expected + 123
    with pytest.raises(ValueError, match='admission'):
        json_admission(raw, expected - 1)


def test_scanner_random_malformed_bytes_preserve_admission():
    import random

    from phy.apps.large_recording.history_memory import json_admission

    rng = random.Random(1249)
    alphabet = b'{}[],:"\\0129eE+-.truefalsn \t\r\n\xff'
    for _ in range(500):
        raw = bytes(rng.choice(alphabet) for _ in range(rng.randrange(1, 200)))
        assert json_admission(raw, WORKING_BYTES) == legacy_json_charge(raw)


def test_fast_scanner_never_decodes_before_structural_admission(monkeypatch):
    from phy.apps.large_recording.history_memory import decode_json

    raw = b'[' + b'{"a":1},' * 10000 + b'{}]'

    def no_decode(*args, **kwargs):
        pytest.fail('decoder ran before structural admission')

    monkeypatch.setattr(json, 'loads', no_decode)
    with pytest.raises(ValueError, match='admission'):
        decode_json(raw, legacy_json_charge(raw) - 1)


def test_history_budget_scales_with_available_memory(monkeypatch):
    from phy.apps.large_recording import automatic_preparation, history_memory
    from phy.apps.large_recording.history_memory import (
        HISTORY_MEMORY_BYTES,
        HISTORY_MEMORY_ENV,
        HISTORY_MEMORY_UNKNOWN,
        history_memory_budget,
    )

    monkeypatch.delenv(HISTORY_MEMORY_ENV)

    def default_with(available):
        monkeypatch.setattr(automatic_preparation, 'available_resources', lambda: (1, available))
        monkeypatch.setattr(history_memory, '_DEFAULT_BUDGET', [])
        return history_memory_budget()

    assert default_with(187 * 1024**3) == HISTORY_MEMORY_BYTES  # capped at 8 GiB
    assert default_with(4 * 1024**3) == 512 * 1024**2  # one eighth
    assert default_with(256 * 1024**2) == WORKING_BYTES  # never below the earlier limit
    assert default_with(None) == HISTORY_MEMORY_UNKNOWN
    assert history_memory_budget(12345) == 12345  # explicit values are used as given
    monkeypatch.setenv(HISTORY_MEMORY_ENV, str(3 * 1024**3))
    assert history_memory_budget() == 3 * 1024**3
    monkeypatch.setenv(HISTORY_MEMORY_ENV, 'many')
    with pytest.raises(ValueError, match='positive byte limit'):
        history_memory_budget()
    with pytest.raises(ValueError, match='positive byte limit'):
        history_memory_budget(0)


def test_refusal_names_the_need_the_limit_and_the_remedy():
    from phy.apps.large_recording.history_memory import HISTORY_MEMORY_ENV, require

    with pytest.raises(ValueError, match='admission') as refused:
        require(5_000_000, 4_000_000)
    message = str(refused.value)
    assert '5,000,000' in message and '4,000,000' in message
    assert HISTORY_MEMORY_ENV in message and '--parent-history-memory-bytes' in message


def test_restore_compilation_limit_follows_the_history_budget(monkeypatch):
    from phy.apps.large_recording.history_memory import HISTORY_MEMORY_ENV

    c = catalog(width=8, depth=2)
    assert node_slots(c)  # the pinned test budget admits this small history
    monkeypatch.setenv(HISTORY_MEMORY_ENV, str(8 * 1024**3))
    assert node_slots(c)


def test_frame_index_is_not_charged_to_the_metadata_cap(tmp_path):
    from phy.apps.large_recording.history_frames import FrameWriter
    from phy.apps.large_recording.history_tables import persist

    # A recording long enough for a 15 MiB index (about 10.7 G spikes) used to leave
    # 1 MiB for the tables, and failed at the end of the replay.
    with open(tmp_path / 'frames.idx', 'wb') as stream:
        stream.truncate(15 * 1024**2)
    catalog = {'counts': [1_000_000] * 250_000, 'version': 2}  # about 2 MB of tables
    on_disk = persist(tmp_path, catalog, memory_bytes=2**30)
    # Over 16 MiB on disk in all; only the tables count against the metadata cap.
    assert 16 * 1024**2 < on_disk < 18 * 1024**2

    # More frames than 16 MiB of index records (above about 11.4 G spikes).
    writer = FrameWriter(
        tmp_path / 'frames.bin', max_bytes=2**40, metadata_reserve=0, memory_bytes=2**30
    )
    try:
        writer.frame_count = 16 * 1024**2 // 96 + 1
        writer.write(np.zeros(4, dtype=np.uint32), {})
        assert writer.frame_count == 16 * 1024**2 // 96 + 2
    finally:
        writer.close()


@pytest.mark.parametrize('count', [0, 13, 1.0, True])
def test_frame_count_must_fit_the_rows(tmp_path, count):
    from phy.apps.large_recording.history_v2 import validate
    from phy.apps.large_recording.source import Source, hash_json
    from phy.apps.large_recording.tests.test_parent_history import first_round

    _, applied, _, _ = first_round(tmp_path)
    with Source(applied / 'params.py', batch_size=2) as source:
        catalog = copy.deepcopy(source.parent_history)
        identity, revision, n_rows = source.identity, source.revision, source.n_spikes
    assert n_rows == 12 and catalog['frames']['count'] >= 1
    validate(copy.deepcopy(catalog), identity, revision, n_rows)
    catalog['frames']['count'] = count
    catalog.pop('binding')
    catalog['binding'] = hash_json(catalog)
    with pytest.raises(ValueError, match='frame index descriptor'):
        validate(catalog, identity, revision, n_rows)
