"""Manifest-gated template controller for bounded recording evidence."""

import logging
import weakref
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
from phylib.io.model import get_template_params
from phylib.utils import Bunch, connect, emit, unconnect

from phy.cluster._propositions import (
    MergePropositionController,
    decode_curation_mapping,
    decode_review_mapping,
)

from ..base import TemplateMixin, WaveformMixin, _allocate_spike_counts, _sample_spikes_evenly
from ..template.gui import TemplateController
from .curation import BoundedSession
from .jitter import FIELD as JITTER_FIELD
from .model import BoundedTemplateModel
from .similarity_service import BoundedSimilarityService
from .statistics import window_correlograms, window_isi
from .supervisor import BoundedSupervisor
from .view_worker import (
    LockedWaveforms,
    ViewJobRunner,
    identities_current,
    membership_rows,
    snapshot_window_correlograms,
)
from .views import EvidenceAmplitudeView, SampledCorrelogramView, SampledISIView

logger = logging.getLogger(__name__)


class BoundedTemplateController(TemplateController):
    gui_name = 'BoundedTemplateGUI'
    # Bounded mode has its own state namespace and initial view list. Importing
    # ordinary saved dock geometry would suppress the new evidence views.
    default_state_path = None
    default_views = (
        'UnitStabilityView',
        'WaveformView',
        'EvidenceAmplitudeView',
        'FeatureView',
        'ProbeView',
        'SampledISIView',
        'SampledCorrelogramView',
    )

    def __init__(self, dir_path=None, model=None, **kwargs):
        if model is not None:
            raise ValueError(
                'Open bounded packages from their directory, without a supplied model.'
            )
        # Waveform loading/filtering and sampled window correlograms run in
        # per-view workers; False restores synchronous GUI-thread evaluation.
        self.async_evidence = bool(kwargs.pop('async_evidence', True))
        self._view_runners = []
        self._recovery_enabled = kwargs.pop('recovery_enabled', True)
        self._recovery_root = kwargs.pop('recovery_root', None)
        if self._recovery_root is None and kwargs.get('config_dir') is not None:
            # Explicit controller configurations keep their recovery data local
            # to that configuration; the normal default is persistent app data.
            self._recovery_root = Path(kwargs['config_dir']) / 'recovery'
        self.bounded_session = BoundedSession(dir_path)
        self.evidence_window_index = 0
        kwargs['enable_threading'] = False
        kwargs.update(get_template_params(Path(dir_path) / 'params.py'))
        kwargs.pop('dir_path', None)
        super().__init__(dir_path=dir_path, **kwargs)

    def _create_model(self, dir_path=None, **kwargs):
        model = BoundedTemplateModel(dir_path=dir_path, session=self.bounded_session, **kwargs)
        if model.sample_rate != self.bounded_session.manifest['sample_rate']:
            model.close()
            raise ValueError('Bounded params sampling rate disagrees with the manifest.')
        model.spike_clusters = self.bounded_session.assignments.copy()
        model.metadata = deepcopy(self.bounded_session.metadata)
        model.duration = self.bounded_session.manifest['num_samples'] / model.sample_rate

        def reject_save(*args, **kwargs):
            raise ValueError('Save bounded curation through supervisor.save() as one transaction.')

        model.save_spike_clusters = reject_save
        model.save_metadata = reject_save
        model.save_spikes_subset_waveforms = reject_save
        # Background waveform jobs and GUI-thread readers (features, raw
        # amplitudes) share stateful raw/compressed readers: serialize them.
        model.get_waveforms = LockedWaveforms(model.get_waveforms)
        model.freeze_source()
        return model

    def _cache_methods(self):
        # Ordinary persistent feature caches omit the current evidence window.
        # Bounded queries are already capped; evaluate them against live state.
        # Table columns derived from a unit's main template are cached below by
        # exact inputs instead (see `_derived_cache`).
        return

    # Derived per-unit table values
    # -------------------------------------------------------------------------
    # The cluster table derives ch, sh, depth and amp from each unit's main
    # template, several times per row, and live summaries rebuild every row. These
    # caches are scoped to the current model; the main template is keyed by the
    # identity of the unit's authoritative membership array, which every supported
    # clustering operation (including undo, reset and parent restoration) replaces
    # rather than mutating: a replaced array is a cache miss.

    _TEMPLATE_FOR_CLUSTER_CACHE_SLACK = 1024

    def _derived_cache(self, name):
        caches = self.__dict__.get('_derived_caches')
        if caches is None or caches[0]() is not self.model:
            caches = (weakref.ref(self.model), {})
            self._derived_caches = caches
        return caches[1].setdefault(name, {})

    def get_template_for_cluster(self, cluster_id):
        """Return the most frequent template of a unit, the lowest ID among ties."""
        rows = self.supervisor.clustering.spikes_per_cluster[cluster_id]
        cache = self._derived_cache('template_for_cluster')
        entry = cache.get(cluster_id)
        if entry is not None and entry[0]() is rows:
            return entry[1]
        st = np.asarray(self.model.spike_templates[rows]).ravel()
        if st.size == 0 or st.dtype.kind not in 'iu' or (st.dtype.kind == 'i' and st.min() < 0):
            result = super().get_template_for_cluster(cluster_id)
        else:
            # Same result as the sorting implementation: bincount's argmax is
            # the lowest template ID among the most frequent ones.
            result = st.dtype.type(np.argmax(np.bincount(st)))
        live = self.supervisor.clustering.spikes_per_cluster
        if len(cache) >= len(live) + self._TEMPLATE_FOR_CLUSTER_CACHE_SLACK:
            for unit, (identity, _) in tuple(cache.items()):
                if live.get(unit) is not identity():
                    del cache[unit]
        cache[cluster_id] = (weakref.ref(rows), result)
        return result

    def get_best_channels(self, cluster_id):
        """Return the best channels of a unit, cached per main template."""
        template_id = self.get_template_for_cluster(cluster_id)
        cache = self._derived_cache('best_channels')
        channels = cache.get(int(template_id))
        if channels is None:
            template = self.model.get_template(template_id)
            if not template:
                # Cluster-dependent fallback (stored waveforms): not cached.
                return super().get_best_channels(cluster_id)
            channels = np.array(template.channel_ids, copy=True)
            channels.flags.writeable = False
            cache[int(template_id)] = channels
        # Callers own the returned array, as with a freshly built template.
        return channels.copy()

    def get_template_amplitude(self, template_id):
        """Return a template's peak-to-peak amplitude, cached per template."""
        cache = self._derived_cache('template_amplitude')
        key = int(template_id)
        if key not in cache:
            cache[key] = super().get_template_amplitude(template_id)
        return cache[key]

    def _set_similarity_functions(self):
        super()._set_similarity_functions()
        provider = self.similarity_functions['template']
        self._builtin_similarity = (provider, getattr(provider, 'score_candidates', None))

    def _new_view_runner(self, name):
        if not self.async_evidence:
            return None
        runner = ViewJobRunner(name)
        self._view_runners.append(runner)
        return runner

    def _close_view_runner(self, runner):
        if runner is not None:
            runner.close()
            if runner in self._view_runners:
                self._view_runners.remove(runner)

    def wait_evidence_views(self, timeout=10.0):
        """Deliver pending background view results now (tests and scripted use)."""
        for _ in range(8):
            runners = [r for r in self._view_runners if r.pending]
            if not runners:
                return True
            for runner in runners:
                if not runner.wait(timeout):
                    return False
        return not any(r.pending for r in self._view_runners)

    def close(self, close_model=True):
        # Join view workers before anything they read (model arrays, readers)
        # can be closed; no delivery reaches a view afterwards.
        for runner in tuple(getattr(self, '_view_runners', ())):
            self._close_view_runner(runner)
        supervisor = getattr(self, 'supervisor', None)
        if supervisor is not None:
            supervisor._close_similarity_worker()
            if close_model:
                supervisor._background_similarity = None
        recovery = getattr(self, 'recovery', None)
        if recovery is not None:
            recovery.close()
        actions = getattr(self, '_summary_store_actions', None)
        if actions is not None:
            actions.close()
        cleanup = getattr(self, '_live_summary_cleanup', None)
        if cleanup is not None:
            cleanup()
        service = getattr(self, '_live_summaries', None)
        if service is not None:
            service.close()
            self._live_summaries = None
        column = getattr(self, '_contamination_column', None)
        if column is not None:
            column.close()
            self._contamination_column = None
        super().close(close_model=close_model)
        if close_model:
            self.bounded_session.close()

    def _attach_live_summaries(self, gui):
        service = self._live_summaries
        gui.state.add_local_keys(['LiveSummaries.source_path'])
        source_path = gui.state.get('LiveSummaries', {}).get('source_path')
        if source_path:
            service.retry(source_path=source_path)

        def refresh_summaries():
            if gui._closed:
                return
            supervisor = self.supervisor
            supervisor.refresh_summary_rows()
            emit('bounded_summary_changed', supervisor)

        column = getattr(self, '_contamination_column', None)

        def refresh_contamination(values):
            if not gui._closed:
                self.supervisor.refresh_metric_values(JITTER_FIELD, values)

        @connect(event='bounded_state_changed', sender=self.supervisor)
        def on_state(sender):
            service.synchronize()

        def cleanup():
            service.suspend()
            service.changed.disconnect(refresh_summaries)
            if column is not None:
                column.suspend()
                column.changed.disconnect(refresh_contamination)
            unconnect(on_state, on_closed)
            self._live_summary_cleanup = None

        @connect(event='closed', sender=gui)
        def on_closed(sender):
            cleanup()

        service.changed.connect(refresh_summaries)
        if column is not None:
            column.changed.connect(refresh_contamination)
        self._live_summary_cleanup = cleanup

        @gui.file_actions.add
        def retry_full_summaries():
            """Retry computing exact full-recording summaries after a split."""
            service.retry()
            if column is not None:
                column.retry()

        @gui.file_actions.add(prompt=True)
        def locate_summary_source(path):
            """Locate the original source directory for exact summary computation."""
            source_path = Path(path).expanduser().resolve()
            gui.state['LiveSummaries'] = {'source_path': str(source_path)}
            service.retry(source_path=source_path)
            if column is not None:
                column.retry(source_path=source_path)

        service.resume()
        if column is not None:
            column.resume()

    def get_live_summary(self, cluster_id):
        service = getattr(self, '_live_summaries', None)
        return None if service is None else service.get_summary(int(cluster_id))

    def get_jitter_contamination_median(self, cluster_id):
        """Median over 6 h windows of the unit's jitter-adjusted contamination.

        Computed in the background for every current unit; None while pending,
        when unavailable, or when no window has enough expected pairs.
        """
        service = getattr(self, '_contamination_column', None)
        return None if service is None else service.value(int(cluster_id))

    def get_summary_status(self, cluster_id):
        service = getattr(self, '_live_summaries', None)
        return (
            'Split evidence pending full-data replay.'
            if service is None
            else service.status(int(cluster_id))
        )

    def _set_supervisor(self):
        session = self.bounded_session
        propositions = self._load_merge_propositions()
        self.supervisor = BoundedSupervisor(
            spike_clusters=self.model.spike_clusters.copy(),
            cluster_groups=self.model.metadata.get('group', {}),
            cluster_metrics=self.cluster_metrics,
            metadata_independent_metrics=self._metadata_independent_metrics,
            cluster_labels=self.model.metadata,
            similarity=self.similarity_functions[self.similarity],
            session=session,
            merge_propositions=propositions,
        )
        provider, scorer = self._builtin_similarity
        if (
            scorer is not None
            and getattr(self.get_template_counts, '__func__', None)
            is TemplateMixin.get_template_counts
            and getattr(scorer, '__func__', None) is TemplateController.template_similarity_scores
        ):
            self.supervisor._background_similarity = (
                provider,
                scorer,
                partial(
                    BoundedSimilarityService,
                    self.model.spike_templates,
                    self.model.similar_templates,
                ),
            )
        self.supervisor._validate_native()
        connect(self._on_curation_saved, event='curation_saved', sender=self.supervisor)
        from .recovery_gui import RecoveryCoordinator

        self.recovery = RecoveryCoordinator(
            self, root=self._recovery_root, enabled=self._recovery_enabled
        )
        self.supervisor.recovery = self.recovery

    def _load_merge_propositions(self):
        session = self.bounded_session
        session.validate_proposition_documents()
        self._merge_proposition_sha256 = None
        if not self.enable_merge_propositions:
            return None
        item = session.proposition_documents.get('curation.json')
        if item is None:
            return None
        from .curation import _read_json

        catalog = decode_curation_mapping(
            _read_json(session.path / item['filename']), retired_units=session.retired_units
        )
        self._merge_proposition_sha256 = item['sha256']
        reviews = session.extra_documents.get('curation_review.json')
        if reviews is not None:
            _, mapping = decode_review_mapping(reviews)
            catalog = catalog._replace(reviews=mapping)
        return MergePropositionController(catalog)

    def _set_cluster_metrics(self):
        super()._set_cluster_metrics()
        self.cluster_metrics['full_count'] = self.get_full_count
        self.cluster_metrics['evidence_count'] = lambda c: self.supervisor.n_spikes(c)
        self.cluster_metrics['waveform_count'] = self.get_waveform_count
        self.cluster_metrics['evidence'] = lambda c: (
            self.get_summary_status(c) if self.get_full_count(c) is None else 'sampled windows'
        )
        self.cluster_metrics[JITTER_FIELD] = self.get_jitter_contamination_median
        # Snapshot actual providers before plugins attach. Replacing even a
        # built-in metric name later invalidates its membership-only guarantee.
        self._metadata_independent_metrics = dict(self.cluster_metrics)

    def _set_view_creator(self):
        super()._set_view_creator()
        for name in (
            'ISIView',
            'CorrelogramView',
            'FiringRateView',
            'TraceView',
            'TraceImageView',
        ):
            self.view_creator.pop(name, None)
        self.view_creator.pop('AmplitudeView', None)
        self.view_creator['EvidenceAmplitudeView'] = self.create_evidence_amplitude_view
        self.view_creator['UnitStabilityView'] = self.create_unit_stability_view
        self.view_creator['SampledISIView'] = lambda: SampledISIView(cluster_stat=self._get_isi)
        self.view_creator['SampledCorrelogramView'] = self.create_sampled_correlogram_view

    def create_sampled_correlogram_view(self):
        """Create a sampled correlogram view with row-cluster transfer."""
        from .correlogram_service import CorrelogramService

        def proposition_context():
            supervisor = self.supervisor
            # Rendering must not project/mutate the catalog: table model signals
            # can arrive between a merge's prepared and committed review states.
            controller = supervisor.merge_propositions
            table = supervisor.merge_propositions_view
            return (
                controller.catalog if controller is not None else None,
                supervisor._active_merge_proposition_keys(),
                table.visible_keys() if table is not None else None,
            )

        runner = None
        if type(self)._window_correlograms is BoundedTemplateController._window_correlograms:
            # Subclasses overriding the provider keep their synchronous contract.
            runner = self._new_view_runner('phy-sampled-ccg')
        view = SampledCorrelogramView(
            correlograms=partial(self._window_correlograms, return_baseline=True),
            exclusion_correlograms=partial(self._window_correlograms, return_baseline=True),
            proposition_context=proposition_context,
            sample_rate=self.model.sample_rate,
            full_service=CorrelogramService(self),
            full_default=(self.dir_path / '.phy' / 'correlograms.json').exists(),
            sampled_async=(None if runner is None else (runner, self._sampled_correlogram_job)),
        )

        def cluster_group(cluster_id):
            # The curator's own label colors edge IDs outside pending SLAY
            # groups (white when not labelled or good, grey for MUA/noise);
            # pending group members keep their proposition colors.
            meta = self.supervisor.cluster_meta
            return meta.get('group', cluster_id) if 'group' in meta.fields else None

        view.cluster_group = cluster_group

        @connect(event='cluster', sender=self.supervisor)
        def on_cluster_group_changed(sender, up):
            # Label, undo and redo: redraw only the edge-ID buffers.
            if getattr(up, 'description', '') == 'metadata_group':
                view.refresh_proposition_labels()

        @connect(sender=view)
        def on_request_correlogram_transfer(sender, row_cluster_id, column_cluster_id):
            # The row determines the target for both diagonal and off-diagonal cells.
            self.supervisor.transfer_cluster(row_cluster_id)

        @connect(event='merge_propositions_changed', sender=self.supervisor)
        def on_propositions_changed(sender):
            view.refresh_proposition_labels()

        @connect(event='bounded_state_changed', sender=self.supervisor)
        def on_correlogram_membership_changed(sender):
            # Includes edits, undo and restoration even when selected IDs survive.
            view.full_service.memberships_changed()
            if view.cluster_ids:
                view.plot()

        table_signals = []

        def on_proposition_table_changed(*args):
            view.refresh_proposition_labels()

        @connect(sender=view)
        def on_view_attached(view_, gui):
            connect(on_gui_closed, event='closed', sender=gui)
            connect(on_gui_close_accepted, event='close_accepted', sender=gui)
            table = self.supervisor.merge_propositions_view
            if table is not None:
                # Qt model signals cover clearing a filter as well as applying
                # it; Table's table_filter event only covers nonempty filters.
                table_signals.extend(
                    (
                        table._proxy.rowsInserted,
                        table._proxy.rowsRemoved,
                        table._proxy.modelReset,
                        table._proxy.layoutChanged,
                    )
                )
                for signal in table_signals:
                    signal.connect(on_proposition_table_changed)

        def stop_sampled():
            # After every close veto, before Qt tears down docks and canvases.
            view._cancel_sampled()
            self._close_view_runner(runner)

        def on_gui_close_accepted(sender):
            stop_sampled()
            unconnect(on_gui_close_accepted)

        def cleanup():
            stop_sampled()
            for signal in table_signals:
                signal.disconnect(on_proposition_table_changed)
            table_signals.clear()
            unconnect(
                on_request_correlogram_transfer,
                on_cluster_group_changed,
                on_propositions_changed,
                on_correlogram_membership_changed,
                on_proposition_table_changed,
                on_view_attached,
                on_close_view,
                on_gui_closed,
                on_gui_close_accepted,
            )

        def on_gui_closed(sender):
            cleanup()

        @connect(sender=view)
        def on_close_view(view_, gui):
            cleanup()

        return view

    def _sampled_correlogram_job(self, cluster_ids, bin_size, window_size, **options):
        """GUI thread: capture immutable inputs of a sampled correlogram request.

        The worker never reads live assignments: it rebuilds the selected units'
        rows from read-only membership snapshots, and its result equals
        ``_window_correlograms`` for the memberships at capture time.
        """
        clustering = self.supervisor.clustering
        cluster_ids = list(cluster_ids)
        rows, identities = membership_rows(clustering, cluster_ids)
        job = snapshot_window_correlograms(
            window_correlograms,
            self.model.spike_samples,
            np.array(self.evidence_windows, copy=True),
            rows,
            cluster_ids,
            sample_rate=self.model.sample_rate,
            bin_size=bin_size,
            window_size=window_size,
            return_baseline=True,
            display_normalized=True,
            **options,
        )
        return job, partial(identities_current, clustering, cluster_ids, identities)

    def _waveform_loader(self, cluster_id, waveforms_type, provider):
        """GUI thread: return a worker callable for a built-in waveform provider.

        Spike sampling, channel choice and the current filter are fixed here,
        exactly as the synchronous provider would choose them. Returns None for
        plugin or overridden providers, which keep their synchronous contract.
        """
        cls = type(self)
        if (
            getattr(provider, '__self__', None) is not self
            or '_get_waveforms_with_n_spikes' in vars(self)
            or cls._get_waveforms_with_n_spikes is not WaveformMixin._get_waveforms_with_n_spikes
            or cls._get_waveforms is not WaveformMixin._get_waveforms
        ):
            return None
        function = getattr(provider, '__func__', None)
        if waveforms_type == 'waveforms' and function is WaveformMixin._get_waveforms:
            mean = False
        elif (
            waveforms_type == 'mean_waveforms'
            and function is WaveformMixin._get_mean_waveforms
            and cls._get_mean_waveforms is WaveformMixin._get_mean_waveforms
        ):
            mean = True
        else:
            return None
        load = self._prepare_waveforms_with_n_spikes(
            cluster_id, self._get_waveform_spike_count(cluster_id)
        )
        if not mean:
            return load

        def load_mean():
            b = load()
            if b.data is not None:
                b.data = b.data.mean(axis=0)[np.newaxis, ...]
            b.pop('spike_ids', None)
            b['alpha'] = 1.0
            return b

        return load_mean

    def _get_waveforms_dict(self):
        functions = super()._get_waveforms_dict()
        if not self.bounded_session.manifest['capabilities']['stored_waveforms']:
            functions.pop('waveforms', None)
            functions.pop('mean_waveforms', None)
        return functions

    def create_waveform_view(self):
        view = super().create_waveform_view()
        if view is None:
            return
        plot = view.plot
        runner = self._new_view_runner('phy-waveforms')
        # Latest request token, and the one displayed result reused for redraws
        # that do not change the loaded traces (overlap, labels): bounded memory.
        state = {'token': 0, 'last': None, 'shown': None}

        def clear_previews():
            # Sampling, waveform mode, and channel layout may change the drawn
            # traces. Require a fresh preview rather than leaving stale colors.
            for amplitude_view in getattr(self, '_evidence_amplitude_views', ()):
                amplitude_view.clear_amplitude_split_threshold()

        def plot_and_clear_preview(**kwargs):
            result = plot(**kwargs)
            clear_previews()
            return result

        def plan(cluster_ids, waveforms_type):
            provider = view.waveforms.get(waveforms_type)
            loaders = []
            for cluster_id in cluster_ids:
                loader = self._waveform_loader(cluster_id, waveforms_type, provider)
                if loader is None:
                    return None
                loaders.append(loader)
            return loaders

        def current_key(ids, waveforms_type):
            return (
                tuple(ids),
                waveforms_type,
                self.raw_data_filter.current,
                self.n_spikes_waveforms,
                self.n_spikes_waveforms_total,
            )

        def deliver(token, result, error):
            if view._closed or token != state['token']:
                return
            if error is not None:
                # The previous frame was hidden at request time; keep the view
                # empty and non-interactive until a later request succeeds.
                logger.warning('Waveform loading failed: %s', error)
                view.clear_frame()
                return
            key, identities, bunchs = result
            ids = list(key[0])
            clustering = self.supervisor.clustering
            if (
                not ids
                or not identities_current(clustering, ids, identities)
                or list(view.cluster_ids or ()) != ids
                or current_key(ids, view.waveforms_type) != key
            ):
                # Memberships or view inputs changed after capture without a
                # newer request: never draw old rows; request the current frame.
                async_plot()
                return
            state['last'] = (key, identities, bunchs)
            show(bunchs, ids, key[1])
            clear_previews()

        def show(bunchs, ids, waveforms_type):
            state['shown'] = waveforms_type
            view._plot_bunchs(view._layout_bunchs(bunchs, ids))

        def async_plot(**kwargs):
            if runner is None:
                state['shown'] = view.waveforms_type
                return plot_and_clear_preview(**kwargs)
            if runner.closed or view._closed:
                return
            ids = list(view.cluster_ids or ())
            waveforms_type = view.waveforms_type
            # Any request supersedes a pending result, whatever path it takes.
            state['token'] += 1
            token = state['token']
            if not ids or waveforms_type not in view.waveforms:
                runner.cancel()
                if ids:
                    # No provider for this type: nothing valid to display.
                    view.clear_frame()
                return plot_and_clear_preview(**kwargs)
            if view._displayed_bunchs and (
                view.data_bounds is None or state['shown'] != waveforms_type
            ):
                # The visible traces belong to another waveform type or scale:
                # nothing may re-render them (e.g. a preview) until delivery.
                view._displayed_bunchs = ()
            clear_previews()
            clustering = self.supervisor.clustering
            loaders = plan(ids, waveforms_type)
            if loaders is None:
                # Plugin/overridden providers: synchronous, as before. Hide the
                # previous frame first so a failed or empty load cannot leave it
                # visible; a successful plot restores every layer.
                runner.cancel()
                state['last'] = None
                state['shown'] = waveforms_type
                view.clear_frame()
                return plot(**kwargs)
            _, identities = membership_rows(clustering, ids)
            key = current_key(ids, waveforms_type)
            last = state['last']
            if (
                last is not None
                and last[0] == key
                and identities_current(clustering, ids, last[1])
            ):
                runner.cancel()
                show(last[2], ids, waveforms_type)
                return
            # The visible frame (traces, axes, labels, channel mapping) belongs
            # to another selection, type, filter, or sampling: hide it and
            # disable channel clicks until this request is delivered.
            view.clear_frame()

            def job(check):
                bunchs = []
                for load in loaders:
                    check()
                    bunchs.append(load())
                return key, identities, bunchs

            runner.submit(token, job, deliver)

        view.plot = async_plot

        @connect(event='select')
        def on_empty_selection(sender, cluster_ids=None, **kwargs):
            # Views ignore empty selections and keep their last frame, as in
            # ordinary phy. A frame still pending (or failed) for the previous
            # selection, however, must never be delivered afterwards.
            if (
                cluster_ids
                or runner is None
                or view._closed
                or sender.__class__.__name__ in ('ClusterView', 'SimilarityView')
                or view._displayed_bunchs
            ):
                return
            state['token'] += 1
            runner.cancel()
            view.cluster_ids = []
            view.clear_frame()

        @connect(sender=view)
        def on_view_attached(view_, gui):
            # After every close veto, before Qt tears down docks and canvases.
            connect(on_gui_closed, event='close_accepted', sender=gui)
            connect(on_gui_closed, event='closed', sender=gui)

        def cleanup(*args):
            state['token'] += 1
            state['last'] = None
            self._close_view_runner(runner)
            unconnect(on_view_attached, on_close_view, on_gui_closed, on_empty_selection)

        def on_gui_closed(sender):
            cleanup()

        @connect(sender=view)
        def on_close_view(view_, gui):
            cleanup()

        return view

    def create_feature_view(self):
        if (
            self.model.features is None
            and not self.bounded_session.manifest['capabilities']['stored_waveforms']
        ):
            return
        view = super().create_feature_view()
        if view is not None:
            view.ex_status = self._window_status()
        return view

    def _source_units(self, cluster_id):
        version = self.bounded_session.membership_revision
        cached = getattr(self, '_lineage_cache', None)
        if cached is not None and cached[0] is version:
            return cached[1].get(int(cluster_id))

        def sources(expression):
            if expression['kind'] == 'source':
                return {expression['unit']}
            if expression['kind'] in ('split', 'inherited'):
                return None
            parts = [sources(part) for part in expression['parts']]
            return None if any(part is None for part in parts) else set.union(*parts)

        units = {
            unit: sources(expression)
            for unit, expression in self.bounded_session.membership_snapshot().items()
        }
        self._lineage_cache = version, units
        return units.get(int(cluster_id))

    def get_full_count(self, cluster_id):
        known = self.bounded_session.membership_counts([cluster_id]).get(int(cluster_id))
        if known is not None:
            return int(known)
        units = self._source_units(cluster_id)
        if units is None:
            # The service keeps exact scalar totals; it resolves the summary
            # arrays only when the total is not known yet.
            service = getattr(self, '_live_summaries', None)
            return None if service is None else service.total_count(int(cluster_id))
        if not hasattr(self, '_full_counts'):
            self._full_counts = dict(
                zip(self.bounded_session.unit_ids, self.bounded_session.manifest['counts'])
            )
        counts = self._full_counts
        return sum(int(counts[c]) for c in units)

    def get_waveform_count(self, cluster_id):
        stored = self.model.spike_waveforms
        if stored is None:
            return 0
        if (
            not hasattr(self, '_waveform_membership_cache')
            or self._waveform_membership_cache[0] is not self.bounded_session.membership_revision
        ):
            labels = self.supervisor.clustering.spike_clusters[stored.spike_ids]
            ids, counts = np.unique(labels, return_counts=True)
            self._waveform_membership_cache = (
                self.bounded_session.membership_revision,
                dict(zip(ids, counts)),
            )
        return int(self._waveform_membership_cache[1].get(cluster_id, 0))

    def get_mean_firing_rate(self, cluster_id):
        count = self.get_full_count(cluster_id)
        if count is None:
            return None
        intervals = np.asarray(self.bounded_session.manifest['valid_intervals'])
        exposure = np.sum(intervals[:, 1] - intervals[:, 0]) / self.model.sample_rate
        return count / exposure

    @property
    def evidence_windows(self):
        if not hasattr(self, '_evidence_windows'):
            self._evidence_windows = np.load(
                self.dir_path / self.bounded_session.manifest['windows_file']
            )
        return self._evidence_windows

    def _get_isi(self, cluster_id):
        ids = self.supervisor.clustering.spikes_per_cluster.get(cluster_id, [])
        samples = self.model.spike_samples[ids]
        return Bunch(data=window_isi(samples, self.evidence_windows, self.model.sample_rate))

    def _window_correlograms(
        self,
        cluster_ids,
        bin_size,
        window_size,
        return_baseline=False,
        *,
        exclusion_ms=0.3,
        exclude_auto=False,
        exclude_cross=False,
    ):
        return window_correlograms(
            self.model.spike_samples,
            self.supervisor.clustering.spike_clusters,
            self.evidence_windows,
            cluster_ids,
            self.model.sample_rate,
            bin_size,
            window_size,
            return_baseline=return_baseline,
            exclusion_ms=exclusion_ms,
            exclude_auto=exclude_auto,
            exclude_cross=exclude_cross,
            display_normalized=True,
        )

    def create_unit_stability_view(self):
        from .stability import UnitStabilityView

        return UnitStabilityView(self)

    @property
    def current_evidence_window(self):
        return self.evidence_windows[self.evidence_window_index]

    def _window_ids(self, cluster_id=None):
        start, end = self.current_evidence_window
        if cluster_id is None:
            first, last = np.searchsorted(self.model.spike_samples, [start, end])
            return np.arange(first, last, dtype=np.int64)
        ids = self.supervisor.clustering.spikes_per_cluster.get(
            cluster_id, np.array([], dtype=np.int64)
        )
        times = self.model.spike_samples[ids]
        first, last = np.searchsorted(times, [start, end])
        return ids[first:last]

    def _window_time(self, ids):
        # Subtract int64 samples before floating conversion, even at hour 1000.
        return (
            self.model.spike_samples[ids] - self.current_evidence_window[0]
        ) / self.model.sample_rate

    def _get_feature_view_spike_ids(self, cluster_id=None, load_all=False):
        ids = self._window_ids(cluster_id)
        if self.model.features is None:
            if self.model.spike_waveforms is None:
                return np.array([], dtype=np.int64)
            ids = np.intersect1d(ids, self.model.spike_waveforms.spike_ids)
        if getattr(self.model, 'features_rows', None) is not None:
            ids = np.intersect1d(ids, self.model.features_rows)
        limit = self.n_spikes_features_background if cluster_id is None else self.n_spikes_features
        return ids if load_all else _sample_spikes_evenly(ids, limit)

    def _get_feature_view_spike_times(self, cluster_id=None, load_all=False):
        ids = self._get_feature_view_spike_ids(cluster_id, load_all=load_all)
        if not len(ids):
            return
        start, end = self.current_evidence_window
        return Bunch(
            data=self._window_time(ids),
            spike_ids=ids,
            lim=(0.0, (end - start) / self.model.sample_rate),
        )

    def _resolve_spike_amplitudes(self, spike_ids, name, first_cluster):
        if name == 'source':
            return self.bounded_session.attributes['amplitudes.npy'].reshape(-1)[spike_ids]
        return super()._resolve_spike_amplitudes(spike_ids, name, first_cluster)

    def _evidence_amplitudes(self, cluster_ids, load_all=False, scope='window'):
        def eligible_ids(cluster_id=None):
            if cluster_id is None:
                # Sample conceptual row coordinates before gathering assignments.
                # Interactive updates must not scan all retained spikes.
                first, last = 0, self.model.n_spikes
                if scope == 'window':
                    first, last = np.searchsorted(
                        self.model.spike_samples, self.current_evidence_window
                    )
                count = min(last - first, self.n_spikes_amplitudes_background)
                if not count:
                    return np.array([], dtype=np.int64)
                ids = np.arange(count, dtype=np.int64)
                if count > 1:
                    ids *= last - first - 1
                    ids //= count - 1
                return ids + first
            if scope == 'window':
                return self._window_ids(cluster_id)
            return self.supervisor.clustering.spikes_per_cluster.get(
                cluster_id, np.array([], dtype=np.int64)
            )

        def spike_times(ids):
            if scope == 'window':
                return self._window_time(ids)
            return self.model.spike_samples[ids] / self.model.sample_rate

        active = [c for c in cluster_ids if c is not None]
        eligible = [eligible_ids(c) for c in active]
        counts = _allocate_spike_counts(
            [len(ids) for ids in eligible],
            per_cluster=None if load_all else self.n_spikes_amplitudes,
            total=None if load_all else self.n_spikes_amplitudes_total,
        )
        values = self.bounded_session.attributes['amplitudes.npy'].reshape(-1)
        output = []
        if None in cluster_ids:
            ids = eligible_ids()
            ids = ids[~np.isin(self.supervisor.clustering.spike_clusters[ids], active)]
            ids = _sample_spikes_evenly(ids, self.n_spikes_amplitudes_background)
            ids = ids[np.isfinite(values[ids])]
            output.append(
                Bunch(amplitudes=values[ids], spike_ids=ids, spike_times=spike_times(ids))
            )
        for ids, count in zip(eligible, counts):
            ids = _sample_spikes_evenly(ids, int(count))
            ids = ids[np.isfinite(values[ids])]
            output.append(
                Bunch(amplitudes=values[ids], spike_ids=ids, spike_times=spike_times(ids))
            )
        return output

    def create_evidence_amplitude_view(self):
        array = self.bounded_session.attributes.get('amplitudes.npy')
        if array is None or (array.ndim != 1 and array.shape[1:] != (1,)):
            return
        start, end = self.current_evidence_window

        def amplitudes(cluster_ids, load_all=False):
            return self._evidence_amplitudes(
                cluster_ids, load_all=load_all, scope=view.amplitude_scope
            )

        def split_is_eligible():
            return (
                len(self.supervisor.selected) == 1
                and not self.supervisor.selection.state.is_merge_mode
                and 'amplitudes.npy'
                in self.bounded_session.capabilities['predicate_split_attributes']
            )

        view = EvidenceAmplitudeView(
            amplitudes={'source': amplitudes},
            amplitudes_type='source',
            duration=(end - start) / self.model.sample_rate,
            split_is_eligible=split_is_eligible,
        )
        view._controller = self
        self._evidence_amplitude_views = getattr(self, '_evidence_amplitude_views', [])
        self._evidence_amplitude_views.append(view)
        self._update_amplitude_scope(view)

        @connect(sender=self.supervisor)
        def on_select(sender, cluster_ids, **kwargs):
            view.clear_amplitude_split_threshold()
            self.supervisor._update_graphical_split_action()

        @connect(sender=self.supervisor)
        def on_bounded_state_changed(sender):
            view.clear_amplitude_split_threshold()

        @connect(event='amplitude_split_preview_changed', sender=view)
        def on_preview(sender, **kwargs):
            self.supervisor._update_graphical_split_action()

        @connect(event='view_attached', sender=view)
        def on_attached(sender, gui):
            def visibility_changed(visible):
                if not visible:
                    view.clear_amplitude_split_threshold()
                self.supervisor._update_graphical_split_action()

            view.dock.visibilityChanged.connect(visibility_changed)

        @connect(event='selected_channel_changed')
        @connect(event='selected_feature_changed')
        def on_context_changed(sender):
            if getattr(sender, 'gui', None) is self.supervisor.gui:
                view.clear_amplitude_split_threshold()

        @connect(event='close_view', sender=view)
        def on_close(view_, gui):
            view.clear_amplitude_split_threshold()
            self._evidence_amplitude_views.remove(view)
            for callback in (
                on_select,
                on_bounded_state_changed,
                on_preview,
                on_context_changed,
                on_attached,
                on_close,
            ):
                unconnect(callback)
            self.supervisor._update_graphical_split_action()

        return view

    def _update_amplitude_scope(self, view):
        start, end = self.current_evidence_window
        overview = view.amplitude_scope == 'overview'
        view.duration = self.model.duration if overview else (end - start) / self.model.sample_rate
        if overview:
            view.window_caption = 'Sampled overview | All retained evidence windows'
            if hasattr(view, 'window_label'):
                view.window_label.setText(view.window_caption)
        else:
            view.set_window_context(
                self.evidence_window_index,
                start / self.model.sample_rate,
                end / self.model.sample_rate,
            )
        view.ex_status = (
            'All retained windows; original recording clock; sampled source amplitudes.'
            if overview
            else self._window_status()
        )
        if hasattr(view, 'time_axis_label'):
            view.time_axis_label.setText(
                'Recording time (seconds)' if overview else 'Seconds from window start'
            )
        view.canvas.panzoom.reset()
        if view.cluster_ids:
            view.plot()
        view.update_status()

    def _window_status(self):
        start, end = self.current_evidence_window
        return (
            f'Evidence window {self.evidence_window_index}: {start / self.model.sample_rate:.3f}–'
            f'{end / self.model.sample_rate:.3f} s; time axis is seconds from window start; nonfinite amplitudes omitted.'
        )

    def inspect_evidence_window(self, index):
        index = int(index)
        if not 0 <= index < len(self.evidence_windows):
            raise ValueError('Evidence window index is outside the retained plan.')
        self.evidence_window_index = index
        for view in getattr(self, '_evidence_amplitude_views', ()):
            view.amplitude_scope = 'window'
        gui = getattr(self.supervisor, 'gui', None)
        if gui is not None:
            for view in gui.list_views('FeatureView'):
                view.ex_status = self._window_status()
                view.canvas.panzoom.reset()
                if view.cluster_ids:
                    view.plot()
                view.update_status()

    def create_gui(self, *args, **kwargs):
        from phy.gui.gui import _prompt_save

        from .recovery_gui import wait_operation
        from .recovery_status import attach_checkpoint_status
        from .summary_service import LiveSummaryService

        do_prompt_save = kwargs.get('do_prompt_save', True)
        offer_recovery = kwargs.pop('offer_recovery', do_prompt_save)
        if offer_recovery:
            self.recovery.offer_startup()
        # Only bounded mode supplies this close handler; ordinary saving and
        # prompts remain untouched. Cancellation must leave protection running.
        kwargs['do_prompt_save'] = False
        if getattr(self, '_live_summaries', None) is None:
            self._live_summaries = LiveSummaryService(self.bounded_session)
        if getattr(self, '_contamination_column', None) is None:
            from .contamination_column import ContaminationColumnService

            self._contamination_column = ContaminationColumnService(self)
        gui = super().create_gui(*args, **kwargs)

        @connect(event='close', sender=gui)
        def recovery_close(sender):
            if do_prompt_save and self.supervisor.is_dirty():
                choice = _prompt_save()
                if choice == 'cancel':
                    return False
                try:
                    if choice == 'save':
                        self.supervisor.save()
                        if self.supervisor.is_dirty():
                            return False
                    else:
                        wait_operation(self.recovery.discard(), 'Discarding recovery draft…', gui)
                except Exception:
                    # Status contains the error; preserve the GUI and live work.
                    return False

        @connect(event='closed', sender=gui)
        def recovery_closed(sender):
            self.recovery.suspend()
            unconnect(recovery_close, recovery_closed)

        self.recovery.start()
        attach_checkpoint_status(self, gui)
        gui.setWindowTitle(
            f'phy — Bounded evidence ({self.model.n_spikes:,} / '
            f'{self.bounded_session.manifest["num_spikes"]:,} spikes)'
        )

        @self.supervisor.actions.add(prompt=True, name='Split by source amplitude')
        def split_by_source_amplitude(threshold):
            """Split one selected unit below a source amplitude threshold (source units)."""
            ids = self.supervisor.selected
            if len(ids) != 1:
                raise ValueError('Select one unit for a source-amplitude threshold split.')
            return self.supervisor.split_source_amplitude(ids[0], float(threshold))

        @self.supervisor.actions.add(name='Precompute full correlograms')
        def precompute_full_correlograms():
            """Compute and keep full-recording ACGs and partner CCGs of curated units."""
            from .correlogram_precompute_gui import precompute_full_correlograms

            return precompute_full_correlograms(self, gui)

        @gui.view_actions.add(prompt=True, prompt_default=lambda: self.evidence_window_index)
        def inspect_evidence_window(index):
            """Inspect a retained evidence window by its zero-based index."""
            self.inspect_evidence_window(index)

        split_action = self.supervisor.actions.get('split')
        if split_action is not None:
            self.supervisor._update_graphical_split_action()
            split_action.setToolTip(
                'Selected-row splits cannot assign unseen source spikes; use a source-amplitude predicate.'
            )
        predicate_action = self.supervisor.actions.get('Split by source amplitude')
        if predicate_action is not None:
            predicate_action.setEnabled(
                'amplitudes.npy' in self.bounded_session.capabilities['predicate_split_attributes']
            )

        self._attach_live_summaries(gui)
        from .summary_task_gui import SummaryStoreActions

        self._summary_store_actions = SummaryStoreActions(self, gui)
        return gui
