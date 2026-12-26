"""Stream semantic curation into a new complete sorting, never the source."""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .curation import (
    BoundedSession,
    _digest,
    _fsync_directory,
    _write_json,
    interpret_events,
    project_assignments,
    reference_restore_expressions,
)
from .file_copy import copy_source_file
from .metadata import complete_schema, write_metadata
from .parameters import rewrite_replay_params_bytes
from .parent_history import prepare_history
from .replay_program import AssignmentProgram
from .source import PER_SPIKE, Source, _has_raw_paths, close_array, hash_file, publish_directory
from .streaming import UnitRows, bounded_map, check_cancel, worker_count


def _merge_mapping(unit_ids, events):
    """Resolve a whole-unit merge journal once, independently of spike count."""
    lineage = {int(unit): [int(unit)] for unit in unit_ids}
    for event in events:
        if event['operation'] == 'merge':
            members = []
            for parent in event['parents']:
                members.extend(lineage.pop(parent))
            lineage[event['target']] = members
    mapping = {old: new for new, members in lineage.items() for old in members}
    keys = np.array(sorted(mapping), dtype=np.int64)
    targets = np.array([mapping[int(key)] for key in keys], dtype=np.int64)
    return keys, targets


def _write_metadata(path, metadata, schema=None):
    return write_metadata(path, metadata, schema or {'version': 1, 'tables': []})


# Two int64 counters per final unit and 30 min bin, plus pending tails.
DEFAULT_JITTER_MEMORY_BYTES = 1073741824


def _jitter_accumulator(source, active_units, memory_bytes):
    """One grouped accumulator over every final unit; None if undefined at this rate."""
    from .jitter import GroupedJitterAccumulator, JitterUnavailable, parameters
    from .refractory import BIN_SECONDS

    try:
        parameters(source.sample_rate)
    except JitterUnavailable:
        return None, None
    bin_samples = round(BIN_SECONDS * source.sample_rate)
    n_bins = (int(source.num_samples) + bin_samples - 1) // bin_samples
    units = np.array(sorted(active_units), dtype=np.int64)
    # Counters, then pending spikes: 16 bytes resident and ~64 bytes of scratch.
    counters = len(units) * n_bins * 16
    pending = max(1, (memory_bytes - counters) // 80)
    if counters > memory_bytes or pending < 1024:
        raise ValueError(
            f'Jitter contamination for {len(units)} units × {n_bins} bins needs more than '
            f'{memory_bytes} bytes; raise the jitter memory budget or disable the column.'
        )
    return units, GroupedJitterAccumulator(
        source.sample_rate, bin_samples, n_bins, len(units), max_pending=pending
    )


def _write_jitter_sidecar(stage, units, accumulator, fs, revision, identity):
    """Publish every final unit's median beside, not inside, the curation metadata."""
    from .jitter import SIDECAR, sidecar_document

    observed, expected = accumulator.finish()
    _write_json(
        stage / SIDECAR, sidecar_document(units, observed, expected, fs, revision, identity)
    )


def apply_curation(
    source_params,
    bounded_dir,
    output_dir,
    batch_size=100000,
    workers=1,
    cancel=None,
    progress=None,
    keep_parent_history=False,
    parent_history_max_bytes=17179869184,
    parent_history_max_atoms=65535,
    parent_history_memory_bytes=None,
    jitter_contamination=True,
    jitter_memory_bytes=DEFAULT_JITTER_MEMORY_BYTES,
):
    """Validate identity/revision and replay only the last committed generation.

    The output is published as one new directory after validation. Full source
    arrays remain file-backed; only one assignment batch and the unit map reside
    in memory. Arbitrary selected-row splits have no journal interpretation.

    With ``jitter_contamination``, the replay pass also computes every final
    unit's jitter-adjusted contamination median over 6 h windows. It is written
    to ``_phy_jitter_contamination.json``, bound to the curated revision, which
    the next round reads for its cluster column. Labels and lineage ignore it.
    """
    worker_count(workers)
    check_cancel(cancel)
    session = BoundedSession(bounded_dir)
    source = None
    try:
        if session.checkpoint_path is None:
            raise ValueError('Save a bounded semantic checkpoint before applying curation.')
        manifest = session.manifest
        if keep_parent_history:
            # Refuse in seconds, not after the passes over the full source.
            from .history_v2 import preflight_writer

            parent_history_memory_bytes = preflight_writer(
                session, batch_size, manifest['num_spikes'], parent_history_memory_bytes
            )
        source = Source(
            source_params,
            duration_seconds=manifest['num_samples'] / manifest['sample_rate'],
            valid_intervals=manifest['valid_intervals'],
            batch_size=batch_size,
            workers=workers,
            cancel=cancel,
            progress=progress,
        )
        return _apply_curation(
            source,
            session,
            output_dir,
            batch_size,
            workers,
            cancel,
            progress,
            keep_parent_history,
            parent_history_max_bytes,
            parent_history_max_atoms,
            parent_history_memory_bytes,
            jitter_contamination,
            jitter_memory_bytes,
        )
    finally:
        if source is not None:
            source.close()
        session.close()


def _apply_curation(
    source,
    session,
    output_dir,
    batch_size,
    workers=1,
    cancel=None,
    progress=None,
    keep_parent_history=False,
    parent_history_max_bytes=17179869184,
    parent_history_max_atoms=65535,
    parent_history_memory_bytes=None,
    jitter_contamination=True,
    jitter_memory_bytes=DEFAULT_JITTER_MEMORY_BYTES,
):
    session.validate_proposition_documents()
    manifest = session.manifest
    if 'metadata_schema' in manifest and source.metadata_schema != manifest['metadata_schema']:
        raise ValueError('Source metadata schema changed since bounded preparation.')
    if (
        'metadata_provenance' in manifest
        and source.metadata_provenance != manifest['metadata_provenance']
    ):
        raise ValueError('Source metadata provenance changed since bounded preparation.')
    expected = manifest['source']
    if source.identity != expected['identity']:
        raise ValueError('Source coordinate/feature identity does not match bounded preparation.')
    if source.revision != expected['revision']:
        raise ValueError('Source assignment revision does not match journal parent revision.')
    if source.metadata != session.base_metadata:
        raise ValueError('Bounded base metadata does not match the source metadata revision.')
    if (
        source.unit_ids.tolist() != manifest['unit_ids']
        or source.n_spikes != manifest['num_spikes']
    ):
        raise ValueError('Source catalog or spike count does not match bounded preparation.')
    for name, item in session.proposition_documents.items():
        if hash_file(source.path / name) != item['sha256']:
            raise ValueError('Source proposition documents changed since preparation.')
    # Identity/revision bind the complete source. Validate the actual projection
    # too, so a tampered bounded base cannot silently replay unrelated evidence.
    source_assignments = source.arrays['spike_clusters.npy'].reshape(-1)
    for start in range(0, len(session.global_ids), batch_size):
        rows = session.global_ids[start : start + batch_size]
        if not np.array_equal(
            source_assignments[rows],
            session.base_assignments[start : start + batch_size],
        ):
            raise ValueError('Immutable bounded assignments do not match source rows.')
    from .parent_history import TOKENS

    if session.parent_history is not None:
        if source.parent_history != session.parent_history:
            raise ValueError('Replay parent history binding mismatch.')
        for start in range(0, len(session.global_ids), batch_size):
            rows = session.global_ids[start : start + batch_size]
            if not np.array_equal(
                source.arrays[TOKENS][rows], session.attributes[TOKENS][start : start + batch_size]
            ):
                raise ValueError('Replay parent history selected row alignment mismatch.')
    for name in sorted(source.arrays.keys() & (PER_SPIKE - {'spike_clusters.npy'})):
        bounded = np.load(session.path / name, mmap_mode='r', allow_pickle=False)
        try:
            if bounded.shape != (len(session.global_ids), *source.arrays[name].shape[1:]):
                raise ValueError(f'Bounded attribute has invalid source alignment: {name}.')
            for start in range(0, len(session.global_ids), batch_size):
                rows = session.global_ids[start : start + batch_size]
                if not np.array_equal(
                    source.arrays[name][rows],
                    bounded[start : start + batch_size],
                    equal_nan=True,
                ):
                    raise ValueError(f'Bounded attribute does not match source rows: {name}.')
        finally:
            close_array(bounded)
    active_units, metadata, _ = interpret_events(
        source.unit_ids, session.base_metadata, session.events, session.parent_history
    )
    # Refuse an impossible jitter budget before copying or replaying anything.
    jitter_units, jitter = (
        _jitter_accumulator(source, active_units, jitter_memory_bytes)
        if jitter_contamination
        else (None, None)
    )
    # Dense lookup avoids a binary search per spike. Bound the scratch
    # to one int64 per active unit times four, and never allocate by a
    # potentially enormous sparse cluster ID.
    jitter_lookup = None
    if (
        jitter is not None
        and len(jitter_units)
        and jitter_units[0] >= 0
        and jitter_units[-1] < 4 * len(jitter_units)
    ):
        jitter_lookup = np.full(int(jitter_units[-1]) + 1, -1, dtype=np.int64)
        jitter_lookup[jitter_units] = np.arange(len(jitter_units))
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f'Curated output already exists: {output}.')
    if output == source.path or source.path in output.parents:
        raise ValueError('Curated output must be outside the immutable source directory.')
    output.parent.mkdir(parents=True, exist_ok=True)
    # Unchanged files may clone without allocating their payload. Each fallback
    # checks its full copy cost while retaining this assignment/header reserve.
    estimated_bytes = source.n_spikes * 8 + 1024 * 1024
    free = shutil.disk_usage(output.parent).free
    if free < estimated_bytes:
        raise OSError(
            f'Insufficient disk space for full replay: estimated at least {estimated_bytes:,} bytes, {free:,} available.'
        )
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    curated = None
    assignments = None
    try:
        # Copy only validated canonical assets, not GUI caches or producer reviews.
        copied = 0
        copy_bytes = sum(
            (source.path / name).stat().st_size
            for name in source.arrays
            if name not in ('spike_clusters.npy', TOKENS)
        )
        for name in source.arrays:
            check_cancel(cancel)
            if name not in ('spike_clusters.npy', TOKENS):
                copy_source_file(source.path / name, stage / name, estimated_bytes)
                copied += (source.path / name).stat().st_size
                if progress:
                    progress('copying source files', copied, copy_bytes)
        shutil.copyfile(source.params_path, stage / 'params.py')
        upstream_manifest = source.path / '_phy_spikes_subset.manifest.json'
        if upstream_manifest.exists():
            shutil.copyfile(upstream_manifest, stage / upstream_manifest.name)
        if source.time_base is not None and source.timestamps_path.exists():
            shutil.copyfile(source.timestamps_path, stage / 'timestamps.json')
        # Preserve source params semantics and make external raw paths absolute.
        # The full export can contain no raw traces; immutable array rows suffice.
        dat_path = source.params.get('dat_path')
        if _has_raw_paths(dat_path):
            raw_paths = dat_path if isinstance(dat_path, (list, tuple)) else [dat_path]
            resolved = [
                str((source.path / raw).resolve()) if _has_raw_paths(raw) else raw
                for raw in raw_paths
            ]
            dat_path = resolved if isinstance(dat_path, (list, tuple)) else resolved[0]
        params_path = stage / 'params.py'
        params_path.write_bytes(
            rewrite_replay_params_bytes(
                params_path.read_bytes(),
                num_samples=source.num_samples,
                valid_intervals=source.valid_intervals.tolist(),
                dat_path=dat_path,
            )
        )
        assignments = np.lib.format.open_memmap(
            stage / 'spike_clusters.npy',
            mode='w+',
            dtype=np.int64,
            shape=source.arrays['spike_clusters.npy'].shape,
        )
        flat = assignments.reshape(-1)
        has_split = any(
            event['operation'] in ('threshold_split', 'restore_parents')
            for event in session.events
        )
        keys, targets = (
            (None, None) if has_split else _merge_mapping(source.unit_ids, session.events)
        )
        lookup = UnitRows(keys) if keys is not None else None
        program = (
            AssignmentProgram(source.unit_ids, session.events, session.parent_history)
            if has_split
            else None
        )

        from .parent_history import HistoryWriter

        history_writer = (
            HistoryWriter(
                source,
                session,
                stage,
                max_bytes=parent_history_max_bytes,
                max_atoms=parent_history_max_atoms,
                memory_bytes=parent_history_memory_bytes,
                reserved_bytes=estimated_bytes,
            )
            if keep_parent_history
            else None
        )

        def project(batch):
            check_cancel(cancel)
            values = batch['spike_clusters.npy']
            projected = program.project(values, batch) if has_split else targets[lookup(values)]
            return batch, projected

        jitter_mismatch = False
        for batch, projected in bounded_map(project, source.iter_batches(), workers):
            check_cancel(cancel)
            start, stop = batch['start'], batch['stop']
            flat[start:stop] = projected
            if history_writer is not None:
                history_writer.write(batch, projected)
            if jitter is not None and not jitter_mismatch and len(projected):
                # Source rows are globally time ordered: one grouped pass per batch.
                if jitter_lookup is not None:
                    # Clip invalid IDs only for the lookup and compare with
                    # the original IDs below before using the result.
                    index = jitter_lookup[np.clip(projected, 0, len(jitter_lookup) - 1)]
                    invalid = (
                        index.min() < 0
                        or projected.min() < 0
                        or projected.max() >= len(jitter_lookup)
                    )
                else:
                    index = np.minimum(
                        np.searchsorted(jitter_units, projected), max(len(jitter_units) - 1, 0)
                    )
                    invalid = not len(jitter_units) or not np.array_equal(
                        jitter_units[index], projected
                    )
                if invalid:
                    # Let the independent semantic verifier report the error first.
                    jitter_mismatch = True
                else:
                    jitter.feed(batch['spike_times.npy'], index)
            if progress:
                progress('replaying assignments', stop, source.n_spikes)
        assignments.flush()
        assignments._mmap.close()
        del flat, assignments
        assignments = None
        _write_metadata(stage, metadata, complete_schema(source.metadata_schema, metadata))
        _write_json(stage / '_phy_curation_journal.json', session.events)
        proposition_hashes = {}
        item = session.proposition_documents.get('curation.json')
        if item is not None:
            shutil.copyfile(session.path / item['filename'], stage / 'curation.json')
            proposition_hashes['curation.json'] = hash_file(stage / 'curation.json')
            if proposition_hashes['curation.json'] != item['sha256']:
                raise ValueError('Producer propositions changed during replay.')
        review = session.extra_documents.get('curation_review.json')
        if review is not None and item is not None:
            _write_json(stage / 'curation_review.json', review)
            proposition_hashes['curation_review.json'] = hash_file(stage / 'curation_review.json')
        # Re-reading verifies alignment, full catalog and immutable byte digests.
        curated = Source(
            stage / 'params.py',
            batch_size=batch_size,
            workers=workers,
            cancel=cancel,
            progress=progress,
        )
        if curated.identity != source.identity or curated.n_spikes != source.n_spikes:
            raise ValueError('Curated output changed immutable source coordinates.')
        if curated.metadata != metadata:
            raise ValueError('Curated output metadata failed exact round-trip validation.')
        actual = curated.arrays['spike_clusters.npy'].reshape(-1)
        # The sequential reference resolves its restore memberships once, from
        # the full source catalog, with its own prepared history view: the
        # catalog is admitted once for the pass rather than several times per
        # batch, and nothing is shared with the compiled program or writer.
        reference_restores = (
            reference_restore_expressions(
                source.unit_ids,
                session.events,
                session.parent_history,
                prepared=prepare_history(session.parent_history),
            )
            if has_split
            else None
        )

        def verify(batch):
            check_cancel(cancel)
            start, stop = batch['start'], batch['stop']
            # Keep the sequential reference independent of the compiled writer.
            # This validation is intentionally not replaced by a second call to
            # the new compiler. Merge-only journals retain their existing fast map.
            expected_batch = (
                project_assignments(
                    batch['spike_clusters.npy'],
                    session.events,
                    batch,
                    session.parent_history,
                    restore_expressions=reference_restores,
                )
                if has_split
                else targets[lookup(batch['spike_clusters.npy'])]
            )
            if not np.array_equal(actual[start:stop], expected_batch):
                raise ValueError('Curated output assignments failed semantic replay verification.')
            return stop

        for stop in bounded_map(verify, source.iter_batches(), workers):
            if progress:
                progress('verifying replay', stop, source.n_spikes)
        if history_writer is not None:
            history_writer.finish(curated.revision)
        if jitter_mismatch:
            raise ValueError('Replayed assignments name a unit outside the journal.')
        if jitter is not None:
            _write_jitter_sidecar(
                stage,
                jitter_units,
                jitter,
                source.sample_rate,
                curated.revision,
                curated.identity['sha256'],
            )
        _write_json(
            stage / '_phy_curation_lineage.json',
            {
                'format': 'phy_curation_lineage',
                'format_version': 1,
                'coordinate_identity': source.identity,
                'parent_revision': source.revision,
                'journal_sha256': _digest(session.events),
                'revision': curated.revision,
                'preparation_sha256': _digest(manifest),
                'next_cluster_id': session.next_cluster_id,
                'unit_ids': sorted(active_units),
                'retired_units': session.retired_units,
                'proposition_documents': proposition_hashes,
                'metadata_provenance': session.metadata_provenance,
                'metadata_policy': session.metadata_policy,
                **(
                    {'parent_history_binding': history_writer.catalog['binding']}
                    if history_writer is not None
                    else {}
                ),
            },
        )
        curated.close()
        for path in stage.iterdir():
            if path.is_file():
                # Windows _commit (os.fsync) requires a writable descriptor.
                with path.open('r+b') as stream:
                    os.fsync(stream.fileno())
        _fsync_directory(stage)
        # Refuse replacement even when a racing caller creates the target.
        if output.exists():
            raise FileExistsError(f'Curated output already exists: {output}.')
        session.validate_proposition_documents()
        check_cancel(cancel)
        publish_directory(stage, output)
        _fsync_directory(output.parent)
    except BaseException:
        if 'history_writer' in locals() and history_writer is not None:
            history_writer.close()
        if curated is not None:
            curated.close()
        if assignments is not None:
            assignments._mmap.close()
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return output
