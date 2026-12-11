"""Session spill authentication, scientific roundtrips and bounded ownership."""

import errno
import hashlib
import json
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from phy.apps.large_recording.correlogram_engine import _EvidenceEntry
from phy.apps.large_recording.correlogram_evidence import Capability, CellEvidence
from phy.apps.large_recording.correlogram_session_cache import SessionEvidenceCache


def key(number=0):
    return hashlib.sha256(str(number).encode()).hexdigest()


def entry():
    product = CellEvidence(
        np.array([4, 8, 12, 20, 7], dtype=np.int64),
        np.array([2, 3, 5], dtype=np.int64),
        radius=9,
        zero_through=2,
        populations=(317, 823),
        message='complete',
    )
    return _EvidenceEntry(
        product,
        'source',
        (('spike_times.npy', (1, 2, 400, 12345, 12346)),),
        {'cluster_group.tsv': (1, 3, 64, 23456, 23457)},
    )


def test_roundtrip_fields_orientation_and_immutable_counts(tmp_path):
    cache = SessionEvidenceCache(tmp_path)
    original = entry()
    assert cache.get(key()) is None
    assert cache.put(key(), original)
    result = cache.get(key())
    for name in ('path', 'signatures', 'metadata'):
        assert getattr(result, name) == getattr(original, name)
    for name in ('radius', 'zero_through', 'capability', 'message', 'populations'):
        assert getattr(result.product, name) == getattr(original.product, name)
    for name in ('raw', 'correction'):
        actual = getattr(result.product, name)
        np.testing.assert_array_equal(actual, getattr(original.product, name))
        assert not actual.flags.writeable
        with pytest.raises(ValueError):
            actual.flags.writeable = True
    with pytest.raises(TypeError):
        result.metadata['cluster_group.tsv'] = ()
    used = cache.used_bytes
    assert used > original.product.nbytes
    assert cache.put(key(), original)  # Identical keys do not consume disk twice.
    assert cache.used_bytes == used
    with pytest.raises(ValueError, match='different immutable data'):
        cache.put(key(), _EvidenceEntry(original.product, 'prepared'))
    assert cache.get(key()).product.populations == (317, 823)
    path = cache.path
    cache.close()
    cache.close()
    assert not path.exists()
    assert cache.used_bytes == 0
    assert cache.get(key()) is None
    assert cache.put(key(), original) is False
    assert tmp_path.exists()  # Cleanup owns only the temporary child directory.


@pytest.mark.parametrize('code', [errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC)])
def test_full_temporary_filesystem_pauses_optional_retention(tmp_path, monkeypatch, code):
    cache = SessionEvidenceCache(tmp_path)
    try:
        assert cache.put(key(), entry())
        used = cache.used_bytes

        def no_space(*args):
            raise OSError(code, 'temporary disk full')

        monkeypatch.setattr('os.replace', no_space)
        assert not cache.put(key(1), entry())
        assert cache.full
        assert cache.used_bytes == used
        assert cache.get(key()) is not None
        assert not list(cache.path.glob('*.tmp'))
    finally:
        cache.close()


@pytest.mark.parametrize('path', ['prepared', 'timestamps'])
def test_optional_products_and_source_provenance(tmp_path, path):
    cache = SessionEvidenceCache(tmp_path)
    original = _EvidenceEntry(
        CellEvidence(capability=Capability.MISSING, message='missing record'), path
    )
    assert cache.put(key(), original)
    result = cache.get(key())
    assert result == original
    cache.close()


def test_quota_accounts_metadata_and_retains_admitted_keys(tmp_path):
    sizing = SessionEvidenceCache(tmp_path)
    assert sizing.put(key(), entry())
    size = sizing.used_bytes
    sizing.close()
    cache = SessionEvidenceCache(tmp_path, max_bytes=size * 2 - 1)
    assert cache.put(key(), entry())
    assert not cache.full
    assert not cache.put(key(1), entry())
    assert cache.full
    assert cache.used_bytes == size
    assert cache.get(key(1)) is None
    assert cache.get(key()).product.populations == (317, 823)
    assert not cache.put(key(2), _EvidenceEntry(CellEvidence(), 'prepared'))
    assert len(list(cache.path.iterdir())) == 1
    cache.close()
    empty = SessionEvidenceCache(tmp_path, max_bytes=0)
    assert empty.full and not empty.put(key(), entry())
    empty.close()


def test_corruption_and_replacement_are_never_returned(tmp_path, monkeypatch):
    from phy.apps.large_recording import correlogram_session_cache as module

    cache = SessionEvidenceCache(tmp_path)
    assert cache.put(key(), entry())
    path = cache.path / (key() + '.bin')
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match='changed'):
        cache.get(key())
    # Even if timestamps/identities do not reveal mutation, the expected content
    # digest remains in process memory and must reject changed scientific bytes.
    monkeypatch.setattr(module, '_epoch', lambda stat: cache._entries[key()][2])
    with pytest.raises(ValueError, match='checksum'):
        cache.get(key())
    path.unlink()
    assert cache.get(key()) is None
    cache.close()


@pytest.mark.parametrize(
    'change',
    [
        {'raw': 1000003},
        {'correction': 7},
        {'radius': -1},
        {'populations': [1, -2]},
        {'path': '../../outside'},
        {'capability': 'imagined'},
        {'metadata': {'source': [1, 2]}},
        {'raw': 4},
    ],
)
def test_strict_metadata_validation_even_with_matching_digest(tmp_path, change):
    from phy.apps.large_recording.correlogram_session_cache import _HEADER, _epoch

    cache = SessionEvidenceCache(tmp_path)
    assert cache.put(key(), entry())
    path = cache.path / (key() + '.bin')
    payload = path.read_bytes()
    length = _HEADER.unpack_from(payload)[0]
    document = json.loads(payload[_HEADER.size : _HEADER.size + length])
    document.update(change)
    header = json.dumps(document).encode()
    payload = _HEADER.pack(len(header)) + header + payload[_HEADER.size + length :]
    path.write_bytes(payload)
    cache._entries[key()] = (
        len(payload),
        hashlib.sha256(payload).hexdigest(),
        _epoch(path.stat()),
    )
    with pytest.raises(ValueError):
        cache.get(key())
    cache.close()


def test_negative_counts_rejected_even_with_matching_digest(tmp_path):
    from phy.apps.large_recording.correlogram_session_cache import _epoch

    cache = SessionEvidenceCache(tmp_path)
    assert cache.put(key(), entry())
    path = cache.path / (key() + '.bin')
    payload = path.read_bytes()[:-8] + np.array([-1], dtype='<i8').tobytes()
    path.write_bytes(payload)
    cache._entries[key()] = (
        len(payload),
        hashlib.sha256(payload).hexdigest(),
        _epoch(path.stat()),
    )
    with pytest.raises(ValueError, match='Negative'):
        cache.get(key())
    cache.close()


@pytest.mark.parametrize('invalid', ['../escape', 'a' * 63, 'A' * 64, 123])
def test_keys_cannot_escape_session_directory(tmp_path, invalid):
    cache = SessionEvidenceCache(tmp_path)
    with pytest.raises(ValueError, match='exact SHA256'):
        cache.put(invalid, entry())
    with pytest.raises(ValueError, match='exact SHA256'):
        cache.get(invalid)
    assert not list(cache.path.iterdir())
    cache.close()


def test_failed_publication_cleans_temporary_bytes(tmp_path, monkeypatch):
    from phy.apps.large_recording import correlogram_session_cache as module

    cache = SessionEvidenceCache(tmp_path)

    def fail(*args):
        raise OSError('disk write interrupted')

    monkeypatch.setattr(module.os, 'replace', fail)
    with pytest.raises(OSError, match='interrupted'):
        cache.put(key(), entry())
    assert cache.used_bytes == 0 and not cache.full
    assert not list(cache.path.iterdir())
    assert cache.get(key()) is None
    cache.close()


def test_threaded_access_and_cleanup(tmp_path):
    cache = SessionEvidenceCache(tmp_path)

    def roundtrip(number):
        if cache.put(key(number), entry()):
            result = cache.get(key(number))
            assert result is None or result.product.populations == (317, 823)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(roundtrip, range(16)))
        assert len(list(cache.path.iterdir())) == 16
        futures = [pool.submit(roundtrip, number) for number in range(16, 32)]
        pool.submit(cache.close).result()
        for future in futures:
            future.result()
    assert not cache.path.exists()


def test_sessions_do_not_reuse_spilled_data(tmp_path):
    first = SessionEvidenceCache(tmp_path)
    second = SessionEvidenceCache(tmp_path)
    assert first.path != second.path
    assert first.put(key(), entry())
    assert second.get(key()) is None
    first.close()
    assert second.put(key(), entry())
    second.close()


def test_invalid_dtype_and_correction_are_refused_before_writing(tmp_path):
    from types import SimpleNamespace

    cache = SessionEvidenceCache(tmp_path)
    original = entry()
    invalid = SimpleNamespace(**original.product.__dict__)
    invalid.raw = original.product.raw.astype(np.uint64)
    with pytest.raises(ValueError, match='int64'):
        cache.put(key(), _EvidenceEntry(invalid, 'source'))
    invalid.raw = original.product.raw
    invalid.correction = np.array([3, 99, 2], dtype=np.int64)
    with pytest.raises(ValueError, match='exceeds raw'):
        cache.put(key(), _EvidenceEntry(invalid, 'source'))
    assert cache.used_bytes == 0
    assert not list(cache.path.iterdir())
    cache.close()


def test_cancel_before_serialization_or_atomic_publication(tmp_path, monkeypatch):
    from phy.apps.large_recording import correlogram_session_cache as module

    cache = SessionEvidenceCache(tmp_path)
    cancelled = Event()
    cancelled.set()
    with monkeypatch.context() as patch:
        patch.setattr(module.json, 'dumps', lambda *a, **k: pytest.fail('Cancelled serialization'))
        with pytest.raises(CancelledError):
            cache.put(key(), entry(), cancel=cancelled.is_set)
    assert not list(cache.path.iterdir())

    # The final check runs after the temporary file is flushed and closed, but
    # before replacement can make it visible as an admitted scientific product.
    def cancel_after_write():
        return any(cache.path.glob('*.tmp'))

    with monkeypatch.context() as patch:
        patch.setattr(module.os, 'replace', lambda *a: pytest.fail('Cancelled publication'))
        with pytest.raises(CancelledError):
            cache.put(key(), entry(), cancel=cancel_after_write)
    assert not list(cache.path.iterdir())
    assert cache.used_bytes == 0 and not cache.full
    cache.close()


@pytest.mark.parametrize('failure', ['cancel', 'exception'])
def test_admission_rolls_back_only_new_entries_and_quota_state(tmp_path, failure):
    cache = SessionEvidenceCache(tmp_path, max_entries=2)
    assert cache.put(key(), entry())
    used = cache.used_bytes
    cancelled = Event()
    error = CancelledError if failure == 'cancel' else RuntimeError
    with pytest.raises(error), cache.admission(cancel=cancelled.is_set) as admitted:
        assert admitted is cache
        assert admitted.put(key(), entry())
        assert admitted.put(key(1), entry())
        assert cache.full
        if failure == 'cancel':
            cancelled.set()
        else:
            raise RuntimeError('Aborted admission')
    assert cache.used_bytes == used and not cache.full
    assert set(cache._entries) == {key()}
    assert {path.name for path in cache.path.iterdir()} == {key() + '.bin'}
    assert cache.get(key()).product.populations == (317, 823)
    assert cache.get(key(1)) is None
    assert cache.put(key(2), entry())
    assert cache.full
    # A previously full cache must remain full after a failed transaction.
    with pytest.raises(RuntimeError), cache.admission():
        assert not cache.put(key(3), entry())
        raise RuntimeError('Still full')
    assert cache.full and set(cache._entries) == {key(), key(2)}
    cache.close()


def test_admission_checks_cancellation_before_entry_and_commits_on_success(tmp_path):
    cache = SessionEvidenceCache(tmp_path)
    with pytest.raises(CancelledError), cache.admission(cancel=lambda: True):
        pytest.fail('Cancelled transaction entered')
    with cache.admission() as admitted:
        assert admitted.put(key(), entry())
        assert admitted.put(key(1), entry())
    assert set(cache._entries) == {key(), key(1)}
    cache.close()


def test_wide_stat_identifiers_and_signed_timestamps_roundtrip(tmp_path):
    cache = SessionEvidenceCache(tmp_path)
    signature = (2**127 + 1, 2**128 - 1, 400, -(2**100), 2**100)
    original = replace(
        entry(),
        signatures=(('spike_times.npy', signature),),
        metadata={'cluster_group.tsv': signature},
    )
    assert cache.put(key(), original)
    result = cache.get(key())
    assert result.signatures == original.signatures
    assert result.metadata == original.metadata
    cache.close()


@pytest.mark.parametrize(
    'signature',
    [(1, 2**128, 400, 0, 0), (1, -1, 400, 0, 0), (1, 2, -1, 0, 0), (1, 2, 400, -(2**128), 0)],
)
def test_stat_integer_representation_stays_bounded(tmp_path, signature):
    cache = SessionEvidenceCache(tmp_path)
    with pytest.raises(ValueError, match='signature integer'):
        cache.put(key(), replace(entry(), signatures=(('spike_times.npy', signature),)))
    assert not list(cache.path.iterdir())
    cache.close()


def test_entry_quota_bounds_metadata_and_keeps_existing_keys_usable(tmp_path):
    cache = SessionEvidenceCache(tmp_path, max_entries=1)
    assert cache.put(key(), entry())
    assert cache.full
    used = cache.used_bytes
    assert not cache.put(key(1), entry())
    assert cache.put(key(), entry())
    assert cache.used_bytes == used
    assert len(cache._entries) == 1
    assert cache.get(key()).product.populations == (317, 823)
    cache.close()


@pytest.mark.parametrize('limit', [0, -1, True, 1.5, None])
def test_invalid_entry_quotas_are_refused_before_directory_creation(tmp_path, limit):
    with pytest.raises(ValueError, match='positive integer'):
        SessionEvidenceCache(tmp_path, max_entries=limit)
    assert not list(tmp_path.iterdir())


def test_session_publication_flushes_without_cross_session_fsync(tmp_path, monkeypatch):
    from phy.apps.large_recording import correlogram_session_cache as module

    cache = SessionEvidenceCache(tmp_path)
    monkeypatch.setattr(module.os, 'fsync', lambda *a: pytest.fail('Ephemeral entry fsync'))
    original_replace = module.os.replace

    def checked_replace(source, destination):
        # All buffered bytes must be readable before atomic publication.
        assert source.stat().st_size == len(source.read_bytes()) > 0
        original_replace(source, destination)

    monkeypatch.setattr(module.os, 'replace', checked_replace)
    assert cache.put(key(), entry())
    assert cache.get(key()).product.populations == (317, 823)
    cache.close()


def test_admission_never_traverses_preexisting_index(tmp_path):
    class Index(dict):
        def __iter__(self):
            pytest.fail('Admission traversed the preexisting index')

        keys = items = values = __iter__

    cache = SessionEvidenceCache(tmp_path)
    assert cache.put(key(), entry())
    cache._entries = Index(cache._entries)
    with cache.admission():
        assert cache.put(key(1), entry())
    used = cache.used_bytes
    with pytest.raises(RuntimeError), cache.admission():
        assert cache.put(key(2), entry())
        raise RuntimeError('Rollback without scanning')
    assert cache.used_bytes == used
    assert cache.get(key()) is not None
    assert cache.get(key(1)) is not None
    assert cache.get(key(2)) is None
    cache.close()


def test_nested_admissions_merge_successful_child_into_parent_rollback(tmp_path):
    cache = SessionEvidenceCache(tmp_path, max_entries=4)
    assert cache.put(key(), entry())
    used = cache.used_bytes
    with pytest.raises(RuntimeError), cache.admission():
        assert cache.put(key(1), entry())
        with cache.admission():
            assert cache.put(key(2), entry())
            assert cache.put(key(1), entry())  # Existing keys never enter the child journal.
        assert cache.put(key(3), entry())
        assert cache.full
        raise RuntimeError('Parent rollback includes committed child')
    assert cache.used_bytes == used and not cache.full
    assert set(cache._entries) == {key()}
    assert {path.name for path in cache.path.iterdir()} == {key() + '.bin'}
    assert not cache._admissions
    cache.close()


def test_nested_admission_failure_preserves_parent_and_later_commit(tmp_path):
    cache = SessionEvidenceCache(tmp_path, max_entries=3)
    with cache.admission():
        assert cache.put(key(), entry())
        used = cache.used_bytes
        with pytest.raises(RuntimeError), cache.admission():
            assert cache.put(key(1), entry())
            assert cache.put(key(2), entry())
            assert cache.full
            raise RuntimeError('Only the child rolls back')
        assert cache.used_bytes == used and not cache.full
        assert set(cache._entries) == {key()}
        assert cache.put(key(3), entry())
    assert set(cache._entries) == {key(), key(3)}
    assert cache.get(key()) is not None and cache.get(key(3)) is not None
    assert not cache._admissions
    cache.close()
