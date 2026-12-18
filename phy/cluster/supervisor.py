"""Manual clustering GUI component."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import inspect
import logging
import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from numbers import Integral

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui.actions import Actions
from phy.gui.qt import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    Qt,
    _block,
    _wait,
    set_busy,
)
from phy.gui.widgets import Barrier, Table, _uniq
from phy.utils.selection import SelectionIntent, SelectionMutation

from ._history import GlobalHistory
from ._proposition_view import MergePropositionsView
from ._propositions import PropositionStatus
from ._selection import CurationSelectionController, SelectionChange
from ._utils import create_cluster_meta
from .clustering import Clustering
from .similarity import SimilarityRows, combined_similarity

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def _process_ups(ups):  # pragma: no cover
    """This function processes the UpdateInfo instances of the two
    undo stacks (clustering and cluster metadata) and concatenates them
    into a single UpdateInfo instance."""
    ups = tuple(up for up in ups if up is not None)
    if len(ups) == 0:
        return
    elif len(ups) == 1:
        return ups[0]
    up = ups[0]
    for other in ups[1:]:
        up.update(other)
    return up


def _ensure_all_ints(l):
    if l is None or l == []:
        return
    for i in range(len(l)):
        l[i] = int(l[i])


# -----------------------------------------------------------------------------
# Tasks
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class QueuedTask:
    """One callback-compatible action with its explicit pre-action selection."""

    sender: object
    name: str
    args: tuple
    kwargs: dict
    selection_before: object = None
    next_similar_before: int | None = None

    def __iter__(self):
        # Preserve the long-standing internal four-value task unpacking contract.
        return iter((self.sender, self.name, self.args, self.kwargs))


class TaskLogger:
    """Internal object that gandles all clustering actions and the automatic actions that
    should follow as part of the "wizard"."""

    # Whether to auto select next clusters after a merge.
    auto_select_after_action = False

    def __init__(self, cluster_view=None, similarity_view=None, supervisor=None):
        self.cluster_view = cluster_view
        self.similarity_view = similarity_view
        self.supervisor = supervisor
        self._processing = False
        # List of tasks that have completed.
        self._history = []
        # Tasks that have yet to be performed.
        self._queue = []

    def enqueue(self, sender, name, *args, output=None, **kwargs):
        """Enqueue an action, which has a sender, a function name, a list of arguments,
        and an optional output."""
        logger.log(
            5,
            'Enqueue %s %s %s %s (%s)',
            sender.__class__.__name__,
            name,
            args,
            kwargs,
            output,
        )
        selection = getattr(self.supervisor, 'selection', None)
        selection_before = selection.snapshot() if selection is not None else None
        next_similar_before = None
        if self.similarity_view is not None and hasattr(self.similarity_view, '_selected_payload'):
            next_similar_before = self.similarity_view._selected_payload()['next']
        self._queue.append(
            QueuedTask(
                sender=sender,
                name=name,
                args=args,
                kwargs=kwargs,
                selection_before=selection_before,
                next_similar_before=next_similar_before,
            )
        )

    def dequeue(self):
        """Dequeue the oldest item in the queue."""
        return self._queue.pop(0) if self._queue else None

    def _callback(self, task, output):
        """Called after the execution of an action in the queue.

        Will add the action to the history, with its input, enqueue subsequent actions, and
        ensure these actions are immediately executed.

        """
        # Log the task and its output.
        self._log(task, output)
        if hasattr(self.supervisor, '_selection_task_completed'):
            self.supervisor._selection_task_completed(task, output)
        # Find the post tasks after that task has completed, and enqueue them.
        self.enqueue_after(task, output)
        # Loop.
        self.process()

    def _eval(self, task):
        """Evaluate a task and call a callback function."""
        sender, name, args, kwargs = task
        logger.log(5, 'Calling %s.%s(%s)', sender.__class__.__name__, name, args, kwargs)
        f = getattr(sender, name)
        callback = partial(self._callback, task)
        argspec = inspect.getfullargspec(f)
        argspec = argspec.args + argspec.kwonlyargs
        if 'callback' in argspec:
            f(*args, **kwargs, callback=callback)
        else:
            # HACK: use on_cluster event instead of callback.
            def _cluster_callback(tsender, up):
                self._callback(task, up)

            connect(_cluster_callback, event='cluster', sender=self.supervisor)
            try:
                f(*args, **kwargs)
            finally:
                # An exception after a clustering event must not leave this task's
                # completion callback attached. Otherwise an unrelated later metadata
                # action is replayed as completion of the failed task.
                unconnect(_cluster_callback)

    def process(self):
        """Process all tasks in queue."""
        self._processing = True
        task = self.dequeue()
        if not task:
            self._processing = False
            return
        # Process the first task in queue, or stop if the queue is empty.
        try:
            self._eval(task)
        except Exception:
            self._processing = False
            self._queue.clear()
            raise

    def enqueue_after(self, task, output):
        """Enqueue tasks after a given action."""
        sender, name, args, kwargs = task
        f = lambda *args, **kwargs: logger.log(5, 'No method _after_%s', name)
        getattr(self, f'_after_{name}', f)(task, output)

    def _after_merge(self, task, output):
        """Tasks that should follow a merge."""
        selection_before = task.selection_before
        if selection_before is not None and selection_before.is_merge_mode:
            self.supervisor._finish_merge(output, selection_before)
            return
        self.supervisor._select_after_merge(
            output,
            selection_before,
            auto_select=self.auto_select_after_action,
            next_similar=task.next_similar_before,
        )

    def _after_split(self, task, output):
        """Tasks that should follow a split."""
        self.supervisor._select_after_split(output)

    def _after_move(self, task, output):
        """Tasks that should follow a move."""
        self.supervisor._select_after_move(task.selection_before, output.metadata_changed)

    def _after_undo(self, task, output):
        """Selection restoration is owned by contextual GlobalHistory entries."""

    def _after_redo(self, task, output):
        """Selection restoration is owned by contextual GlobalHistory entries."""

    def _log(self, task, output):
        """Add a completed task to the history stack."""
        sender, name, args, kwargs = task
        assert sender
        assert name
        logger.log(
            5,
            'Log %s %s %s %s (%s)',
            sender.__class__.__name__,
            name,
            args,
            kwargs,
            output,
        )
        args = [a.tolist() if isinstance(a, np.ndarray) else a for a in args]
        task = (sender, name, args, kwargs, output)
        # Avoid successive duplicates (even if sender is different).
        if not self._history or self._history[-1][1:] != task[1:]:
            self._history.append(task)

    def log(self, sender, name, *args, output=None, **kwargs):
        """Add a completed task to the history stack."""
        self._log((sender, name, args, kwargs), output)

    def last_task(self, name=None, name_not_in=()):
        """Return the last executed task."""
        for sender, name_, args, kwargs, output in reversed(self._history):
            if (name and name_ == name) or (name_not_in and name_ and name_ not in name_not_in):
                assert name_
                return (sender, name_, args, kwargs, output)

    def show_history(self):
        """Show the history stack."""
        print('=== History ===')
        for sender, name, args, kwargs, output in self._history:
            print(f'{sender.__class__.__name__: <24} {name: <8}', *args, output, kwargs)

    def has_finished(self):
        """Return whether the queue has finished being processed."""
        return len(self._queue) == 0 and not self._processing


# -----------------------------------------------------------------------------
# Cluster view and similarity view
# -----------------------------------------------------------------------------

_CLUSTER_VIEW_STYLES = """
table tr[data-group='good'] {
    color: #86D16D;
}

table tr[data-group='mua'] {
    color: #afafaf;
}

table tr[data-group='noise'] {
    color: #777;
}
"""


class ClusterView(Table):
    """Display a table of all clusters with metrics and labels as columns. Derive from Table.

    Constructor
    -----------

    parent : Qt widget
    data : list
        List of dictionaries mapping fields to values.
    columns : list
        List of columns in the table.
    sort : 2-tuple
        Initial sort of the table as a pair (column_name, order), where order is
        either `asc` or `desc`.
    skip_masked : bool
        Whether navigation should skip noise and MUA rows.

    """

    _required_columns = ('n_spikes',)
    _column_labels = {'parent_origin': 'Parent'}
    _view_name = 'cluster_view'
    _styles = _CLUSTER_VIEW_STYLES
    _selection_debounce_delay = 50

    def __init__(
        self,
        *args,
        data=None,
        columns=(),
        sort=None,
        skip_masked=True,
        debounce_delay=None,
    ):
        # NOTE: debounce select events.
        if debounce_delay is None:
            debounce_delay = self._selection_debounce_delay
        Table.__init__(
            self,
            *args,
            title=self.__class__.__name__,
            debounce_events=('select',),
            debounce_delay=debounce_delay,
            skip_masked=skip_masked,
        )
        self._set_styles()
        self._reset_table(data=data, columns=columns, sort=sort)
        if self._view_name == 'cluster_view':
            self._count_label = QLabel(self)
            filter_row = QHBoxLayout()
            self.layout().removeWidget(self.filter_edit)
            filter_row.addWidget(self.filter_edit, 1)
            filter_row.addWidget(self._count_label)
            self.layout().insertLayout(0, filter_row)
            for signal in (
                self._proxy.modelReset,
                self._proxy.rowsInserted,
                self._proxy.rowsRemoved,
            ):
                signal.connect(self._update_cluster_count)
            self._update_cluster_count()

    def _update_cluster_count(self):
        total = self._model.rowCount()
        noun = 'cluster' if total == 1 else 'clusters'
        self._count_label.setText(f'{self._proxy.rowCount()} of {total} {noun}')

    def _reset_table(self, data=None, columns=(), sort=None):
        """Recreate the table with specified columns, data, and sort."""
        emit(f'{self._view_name}_init', self)
        # Ensure 'id' is the first column.
        if 'id' in columns:
            columns.remove('id')
        columns = ['id'] + list(columns)
        # A restored unit's original ID reads beside its current ID.
        if 'parent_origin' in columns:
            columns.remove('parent_origin')
            columns.insert(1, 'parent_origin')
        # Add required columns if needed.
        for col in self._required_columns:
            if col not in columns:
                columns += [col]
            assert col in columns
        assert columns[0] == 'id'

        # Keep group metadata available so the table can style rows based on cluster group.
        value_names = columns + [{'data': ['group']}]
        # Default sort.
        sort = sort or ('n_spikes', 'desc')
        self._init_table(columns=columns, value_names=value_names, data=data, sort=sort)

    def set_column_order(self, names):
        """Restore a saved order; a column the saved order predates stays beside ID."""
        names = list(names or ())
        if names and 'parent_origin' in self.columns and 'parent_origin' not in names:
            names.insert(names.index('id') + 1 if 'id' in names else 0, 'parent_origin')
        super().set_column_order(names)

    def _set_styles(self):
        self.add_style(self._styles)

    @property
    def state(self):
        """Return the cluster view state, with the current sort and selection."""

        b = Barrier()
        self.get_current_sort(b('current_sort'))
        self.get_selected(b('selected'))
        b.wait()

        current_sort = tuple(b.result('current_sort')[0][0] or (None, None))
        selected = b.result('selected')[0][0]

        return {
            'current_sort': current_sort,
            'selected': selected,
            'column_order': self.column_order(),
        }

    def set_state(self, state):
        """Set the cluster view state, with a specified sort."""
        sort_by, sort_dir = state.get('current_sort', (None, None))
        if sort_by:
            self.sort_by(sort_by, sort_dir)
        self.set_column_order(state.get('column_order', ()))
        selected = state.get('selected', [])
        if selected:
            self.select(selected)


@dataclass(frozen=True)
class _DeferredSimilarity:
    resolve: object


class SimilarityView(ClusterView):
    """Display a table of clusters with metrics and labels as columns, and an additional
    similarity column.

    This view displays clusters similar to the clusters currently selected
    in the cluster view.

    Events
    ------

    * request_similar_clusters(cluster_id)

    """

    _required_columns = ('n_spikes', 'similarity', 'closest_to')
    _column_labels = {'closest_to': 'Closest to', 'parent_origin': 'Parent'}
    _view_name = 'similarity_view'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._similarity_columns_fitted = False
        self._collecting_background_rank = False
        self._pending_scroll = None
        self._selection_waits_for_rank = None
        self._selection_after_rank = None

    def select(self, ids, callback=None, **kwargs):
        # Programmatic callers can give explicit IDs before the candidate model
        # is populated. Apply the latest explicit selection against this rank.
        if self._selection_waits_for_rank is not None and self._selection_waits_for_rank():
            self._cancel_selection_after_rank()
            self._selection_after_rank = (tuple(ids), callback, kwargs)
            return
        return super().select(ids, callback=callback, **kwargs)

    def _cancel_selection_after_rank(self):
        if self._selection_after_rank is not None:
            _, callback, _ = self._selection_after_rank
            self._selection_after_rank = None
            self._schedule_callback(callback, None)

    def _apply_selection_after_rank(self):
        if self._selection_after_rank is not None:
            ids, callback, kwargs = self._selection_after_rank
            self._selection_after_rank = None
            super().select(ids, callback=callback, **kwargs)

    def set_selected_index_offset(self, n):
        """Set the index of the selected cluster, used for correct coloring in the similarity
        view."""
        Table.set_selected_index_offset(self, n)

    def reset(self, cluster_ids, reference_id=None):
        """Recreate the view for an explicit reference and Cluster-role exclusions."""
        return self._reset(cluster_ids, reference_id=reference_id)

    def _reset(self, cluster_ids, reference_id=None, request_rank=None):
        if not len(cluster_ids):
            self.remove_all_and_add([], fit_columns=False)
            return
        reference_id = cluster_ids[-1] if reference_id is None else reference_id
        if reference_id not in cluster_ids:
            raise ValueError('The similarity reference must be selected in the Cluster View.')
        responses = {}
        self._collecting_background_rank = request_rank is not None
        try:
            for seed in cluster_ids:
                similar = emit('request_similar_clusters', self, seed)
                # Keep the first scalar responder authoritative, including an empty response.
                responses[seed] = similar[0] if similar else []
        finally:
            self._collecting_background_rank = False
        if all(isinstance(rows, _DeferredSimilarity) for rows in responses.values()):
            self.remove_all_and_add([], fit_columns=False)
            request_rank(tuple(cluster_ids), reference_id)
            return
        responses = {
            seed: rows.resolve() if isinstance(rows, _DeferredSimilarity) else rows
            for seed, rows in responses.items()
        }
        rows_by_id = {row['id']: row for rows in responses.values() for row in rows}
        scorers = [getattr(rows, 'score_candidates', None) for rows in responses.values()]
        scorer = scorers[0] if scorers and all(s == scorers[0] for s in scorers) else None
        ranked = combined_similarity(
            cluster_ids,
            lambda seed: [(row['id'], row['similarity']) for row in responses[seed]],
            live_ids=getattr(self, '_live_cluster_ids', lambda: rows_by_id)(),
            score_candidates=scorer,
        )
        self._set_ranked_rows(ranked, rows_by_id.__getitem__, singleton=len(responses) == 1)
        return list(responses.values())

    def _set_ranked_rows(self, ranked, cluster_info, *, singleton):
        rows = [
            dict(cluster_info(unit), similarity=score, closest_to=seed)
            for unit, score, seed in ranked
        ]
        if singleton:
            for rank, row in enumerate(rows):
                row['_similarity_rank'] = rank
        fit_columns = bool(rows) and not self._similarity_columns_fitted
        self.remove_all_and_add(rows, fit_columns=fit_columns)
        if fit_columns:
            # Fit once; subsequent discovery must preserve the user's column widths.
            self.table_view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
            self._similarity_columns_fitted = True


class MergeView(Table):
    """Display the ordered contents of the temporary Merge workspace."""

    def __init__(self, *args, data=None, columns=(), **kwargs):
        super().__init__(*args, title='MERGE MODE', debounce_events=(), **kwargs)
        columns = (
            ['id']
            + (['parent_origin'] if 'parent_origin' in columns else [])
            + [column for column in columns if column not in ('id', 'parent_origin')]
        )
        self._column_labels = {'parent_origin': 'Parent'}
        self._init_table(
            columns=columns,
            value_names=columns + [{'data': ['group']}],
            data=data,
            sort=None,
        )
        self.filter_edit.hide()
        header = self.table_view.horizontalHeader()
        header.setSortIndicatorShown(False)
        header.setSectionsClickable(False)
        # A current row is required by QAbstractItemView to initiate a drag. The
        # selection is local interaction state only; every Merge row remains part of
        # the scientific selection projected through ``_selected_ids``.
        self.table_view.setSelectionMode(QAbstractItemView.SingleSelection)

    def _on_row_clicked(self, index):
        """Rows are workspace members, not an independent selection."""

    def _on_header_clicked(self, section):
        """Merge order changes only through explicit reorder intents."""

    def set_merge_ids(self, cluster_ids, data, color_indices):
        """Project one complete ordered Merge session."""
        self.remove_all_and_add(data, fit_columns=not self._column_widths_fitted)
        self.set_selected_index_mapping(color_indices)
        self.set_selected_ids(cluster_ids)


# -----------------------------------------------------------------------------
# ActionCreator
# -----------------------------------------------------------------------------


class ActionCreator:
    """Companion class to the Supervisor that manages the related GUI actions."""

    default_shortcuts = {
        # Clustering.
        'merge': 'g',
        'split': 'k',
        'label': 'l',
        # Move.
        'move_best_to_noise': 'alt+n',
        'move_best_to_mua': 'alt+m',
        'move_best_to_good': 'alt+g',
        'move_best_to_unsorted': 'alt+u',
        'move_similar_to_noise': 'ctrl+n',
        'move_similar_to_mua': 'ctrl+m',
        'move_similar_to_good': 'ctrl+g',
        'move_similar_to_unsorted': 'ctrl+u',
        'move_all_to_noise': 'ctrl+alt+n',
        'move_all_to_mua': 'ctrl+alt+m',
        'move_all_to_good': 'ctrl+alt+g',
        'move_all_to_unsorted': 'ctrl+alt+u',
        # Wizard.
        'first': 'home',
        'last': 'end',
        'reset': 'ctrl+alt+space',
        'next': 'space',
        'previous': 'shift+space',
        # Qt maps Meta to the physical Control key on macOS.
        'select_first_similar': 'meta+space' if sys.platform == 'darwin' else 'ctrl+space',
        'select_previous_similar': (
            'meta+shift+space' if sys.platform == 'darwin' else 'ctrl+shift+space'
        ),
        'unselect_similar': 'backspace',
        'toggle_merge_mode': 'v',
        'next_best': 'down',
        'previous_best': 'up',
        # Merge propositions.
        'next_merge_proposition': 'alt+down',
        'previous_merge_proposition': 'alt+up',
        'reject_merge_proposition': 'alt+backspace',
        'reset_merge_proposition': 'alt+shift+backspace',
        # Misc.
        'undo': 'ctrl+z',
        'redo': ('ctrl+shift+z', 'ctrl+y'),
        'clear_filter': 'esc',
    }

    default_snippets = {
        'merge': 'g',
        'split': 'k',
        'label': 'l',
        'select': 'c',
        'filter': 'f',
        'sort': 's',
    }

    def __init__(self, supervisor=None):
        self.supervisor = supervisor

    def add(self, which, name, **kwargs):
        """Add an action to a given menu."""
        # This special keyword argument lets us use a different name for the
        # action and the event name/method (used for different move flavors).
        method_name = kwargs.pop('method_name', name)
        method_args = kwargs.pop('method_args', ())
        emit_fun = partial(emit, 'action', self, method_name, *method_args)
        f = getattr(self.supervisor, method_name, None)
        docstring = inspect.getdoc(f) if f else name
        if not kwargs.get('docstring'):
            kwargs['docstring'] = docstring
        getattr(self, f'{which}_actions').add(emit_fun, name=name, **kwargs)

    def attach(self, gui):
        """Attach the GUI and create the menus."""
        # Create the menus.
        ds = self.default_shortcuts
        dsp = self.default_snippets
        self.edit_actions = Actions(
            gui,
            name='Edit',
            menu='&Edit',
            insert_menu_before='&View',
            default_shortcuts=ds,
            default_snippets=dsp,
        )
        self.select_actions = Actions(
            gui,
            name='Select',
            menu='Sele&ct',
            insert_menu_before='&View',
            default_shortcuts=ds,
            default_snippets=dsp,
        )

        # Create the actions.
        self._create_edit_actions()
        self._create_select_actions()
        self._create_toolbar(gui)

        @connect(sender=gui)
        def on_default_actions_created(sender):
            self._place_merge_actions_before_save(gui)

        self._place_merge_actions_before_save(gui)

    def _create_edit_actions(self):
        w = 'edit'
        self.add(w, 'undo', set_busy=True, icon='f0e2')
        self.add(w, 'redo', set_busy=True, icon='f01e')
        self.edit_actions.separator()

        # Clustering.
        self.add(w, 'merge', set_busy=True, icon='f0c1')
        self.add(w, 'split', set_busy=True)
        self.edit_actions.separator()

        # Move.
        self.add(w, 'move', prompt=True, n_args=2)
        for which in ('best', 'similar', 'all'):
            for group in ('noise', 'mua', 'good', 'unsorted'):
                self.add(
                    w,
                    f'move_{which}_to_{group}',
                    method_name='move',
                    method_args=(group, which),
                    submenu=f'Move {which} to',
                    docstring=f'Move {which} to {group}.',
                )
        self.edit_actions.separator()

        # Label.
        self.add(w, 'label', prompt=True, n_args=2)
        self.edit_actions.separator()

    def _create_select_actions(self):
        w = 'select'

        # Selection.
        self.add(w, 'select', prompt=True, n_args=1)
        self.add(w, 'select_first_similar')
        self.add(w, 'select_previous_similar')
        self.add(
            w,
            'select_n_similar',
            method_name='select_first_similar',
            prompt=True,
            n_args=1,
            prompt_default=lambda: self.supervisor.n_similar_clusters_to_select,
            docstring='Select the first N eligible clusters shown in the similarity view.',
        )
        self.add(w, 'unselect_similar')
        self.add(w, 'toggle_merge_mode', icon='f542')
        self.add(
            w,
            'skip_noise_and_mua',
            method_name='set_skip_masked_clusters',
            checkable=True,
            checked=getattr(self.supervisor, 'skip_masked_clusters', True),
            docstring='Skip noise and MUA clusters when navigating the cluster view.',
        )
        self.select_actions.get('skip_noise_and_mua').setText(
            'Skip noise and MUA in the cluster view'
        )
        self.add(
            w,
            'skip_noise_and_mua_in_similar',
            method_name='set_skip_masked_similar',
            checkable=True,
            checked=getattr(self.supervisor, 'skip_masked_similar', True),
            docstring='Skip noise and MUA clusters when navigating or selecting N similar '
            'clusters in the similarity view.',
        )
        self.select_actions.get('skip_noise_and_mua_in_similar').setText(
            'Skip noise and MUA in the similarity view'
        )
        self.select_actions.separator()

        # Sort and filter
        self.add(w, 'filter', prompt=True, n_args=1)
        self.add(w, 'sort', prompt=True, n_args=1)
        self.add(w, 'clear_filter')

        # Sort by:
        for column in getattr(self.supervisor, 'columns', ()):
            self.add(
                w,
                f'sort_by_{column.lower()}',
                method_name='sort',
                method_args=(column,),
                docstring=f'Sort by {column}',
                submenu='Sort by',
                alias=f's{column.replace("_", "")[:2]}',
            )

        self.select_actions.separator()

        # Navigation. Keep traversal commands together rather than splitting
        # the root menu into several small, related sections.
        submenu = 'Navigation'
        self.add(w, 'first', submenu=submenu)
        self.add(w, 'last', submenu=submenu)
        self.select_actions.separator(submenu=submenu)
        self.add(w, 'reset_wizard', icon='f015', submenu=submenu)
        self.select_actions.separator(submenu=submenu)
        self.add(w, 'next', icon='f061', submenu=submenu)
        self.add(w, 'previous', icon='f060', submenu=submenu)
        self.select_actions.separator(submenu=submenu)
        self.add(w, 'next_best', icon='f0a9', submenu=submenu)
        self.add(w, 'previous_best', icon='f0a8', submenu=submenu)

        proposition_submenu = 'Merge propositions'
        self.add(w, 'next_merge_proposition', submenu=proposition_submenu)
        self.add(w, 'previous_merge_proposition', submenu=proposition_submenu)
        self.add(w, 'reject_merge_proposition', submenu=proposition_submenu)
        self.add(w, 'reset_merge_proposition', submenu=proposition_submenu)

    def _create_toolbar(self, gui):
        gui._toolbar.addAction(self.select_actions.get('reset_wizard'))
        gui._toolbar.addAction(self.select_actions.get('previous_best'))
        gui._toolbar.addAction(self.select_actions.get('next_best'))
        gui._toolbar.addSeparator()
        gui._toolbar.addAction(self.select_actions.get('previous'))
        gui._toolbar.addAction(self.select_actions.get('next'))
        gui._toolbar.addSeparator()
        gui._toolbar.show()

    def _place_merge_actions_before_save(self, gui):
        """Place merge controls beside Save once the default actions exist."""
        save_action = gui.file_actions.get('save')
        if save_action is None:
            return
        toolbar = gui._toolbar
        merge_mode = self.select_actions.get('toggle_merge_mode')
        merge = self.edit_actions.get('merge')
        undo = self.edit_actions.get('undo')
        redo = self.edit_actions.get('redo')
        for action in (
            merge_mode,
            merge,
            undo,
            redo,
            getattr(self, '_merge_history_separator', None),
            getattr(self, '_save_separator', None),
            getattr(self, '_help_separator', None),
        ):
            if action is not None:
                toolbar.removeAction(action)
        toolbar.insertAction(save_action, merge_mode)
        toolbar.insertAction(save_action, merge)
        self._merge_history_separator = toolbar.insertSeparator(save_action)
        toolbar.insertAction(save_action, undo)
        toolbar.insertAction(save_action, redo)
        self._save_separator = toolbar.insertSeparator(save_action)
        help_action = gui.help_actions.get('show_all_shortcuts')
        if help_action is not None:
            self._help_separator = toolbar.insertSeparator(help_action)


# -----------------------------------------------------------------------------
# Clustering GUI component
# -----------------------------------------------------------------------------


def _is_group_masked(group):
    return group in ('noise', 'mua')


def _group_label(group):
    """The label shown in the tables' label column: the group, or 'unsorted'."""
    return group or 'unsorted'


class Supervisor:
    """Component that brings manual clustering facilities to a GUI:

    * `Clustering` instance: merge, split, undo, redo.
    * `ClusterMeta` instance: change cluster metadata (e.g. group).
    * Cluster selection.
    * Many manual clustering-related actions, snippets, shortcuts, etc.
    * Two native Qt tables: `ClusterView` and `SimilarityView`.

    Constructor
    -----------

    spike_clusters : array-like
        Spike-clusters assignments.
    cluster_groups : dict
        Maps a cluster id to a group name (noise, mea, good, None for unsorted).
    cluster_metrics : dict
        Maps a metric name to a function `cluster_id => value`
    similarity : function
        Maps a cluster id to a list of pairs `[(similar_cluster_id, similarity), ...]`
    new_cluster_id : function
        Function that takes no argument and returns a brand new cluster id (smallest cluster id
        not used in the cache).
    sort : 2-tuple
        Initial sort as a pair `(column_name, order)` where `order` is either `asc` or `desc`
    context : Context
        Handles the cache.
    n_similar_clusters_to_select : int
        Number of rows selected by the select-first-similar action. The default is 15.
    skip_masked_clusters : bool
        Whether automatic navigation in the cluster view skips noise and MUA clusters.
        The default is True.
    skip_masked_similar : bool, optional
        Whether navigation and N-similar selection in the similarity view skip noise and
        MUA clusters. Defaults to `skip_masked_clusters`.
    clustering_factory : callable, optional
        Construct the clustering model. Defaults to Clustering; bounded curation
        supplies a guarded implementation with the same constructor interface.
    cluster_meta_factory : callable, optional
        Construct metadata from groups and labels. Defaults to create_cluster_meta.

    Events
    ------

    When this component is attached to a GUI, the following events are emitted:

    * `select(cluster_ids)`
        When clusters are selected in the cluster view or similarity view.
    * `cluster(up)`
        When a clustering action occurs, changing the spike clusters assignment of the cluster
        metadata.
    * `attach_gui(gui)`
        When the Supervisor instance is attached to the GUI.
    * `request_split()`
        When the user requests to split (typically, a lasso has been drawn before).
    * `save_clustering(spike_clusters, cluster_groups, *cluster_labels)`
        When the user wants to save the spike cluster assignments and the cluster metadata.

    """

    default_n_similar_clusters_to_select = 15

    def __init__(
        self,
        spike_clusters=None,
        cluster_groups=None,
        cluster_metrics=None,
        cluster_labels=None,
        similarity=None,
        new_cluster_id=None,
        sort=None,
        context=None,
        n_similar_clusters_to_select=None,
        skip_masked_clusters=True,
        skip_masked_similar=None,
        merge_propositions=None,
        clustering_factory=None,
        cluster_meta_factory=None,
    ):
        super().__init__()
        self.context = context
        self.similarity = similarity  # function cluster => [(cl, sim), ...]
        self._background_similarity = None  # optional (provider, scorer, worker factory)
        self._similarity_worker = None
        self.actions = None  # will be set when attaching the GUI
        self.select_actions = None
        self.gui = None
        self.merge_view = None
        self.merge_propositions_view = None
        self.merge_propositions = merge_propositions
        self._merge_close_callback = None
        self._merge_dock_state = None
        self._table_column_orders = {}
        self._suspend_presentation_order_sync = False
        self._is_dirty = None
        self.parent_lineage = None
        self.parent_origins = {}
        self._sort = sort  # Initial sort requested in the constructor
        # This is populated alongside the existing TaskLogger-derived selection during the
        # migration to an explicit authoritative curation-selection model.
        self.selection = CurationSelectionController()
        self.n_similar_clusters_to_select = self._validate_n_similar_clusters_to_select(
            n_similar_clusters_to_select
            if n_similar_clusters_to_select is not None
            else self.default_n_similar_clusters_to_select
        )
        self.skip_masked_clusters = self._validate_skip_masked_clusters(skip_masked_clusters)
        self.skip_masked_similar = self._validate_skip_masked_clusters(
            self.skip_masked_clusters if skip_masked_similar is None else skip_masked_similar
        )

        # Cluster metrics.
        # This is a dict {name: func cluster_id => value}.
        self.cluster_metrics = cluster_metrics or {}
        self.cluster_metrics['n_spikes'] = self.n_spikes

        # Cluster labels.
        # This is a dict {name: {cl: value}}
        self.cluster_labels = cluster_labels or {}

        self.columns = ['id']  # n_spikes comes from cluster_metrics
        self.columns += list(self.cluster_metrics.keys())
        self.columns += [
            label for label in self.cluster_labels.keys() if label not in self.columns + ['group']
        ]
        # The group as a sortable, filterable column (row colours still follow the group).
        # A producer's own 'label' field keeps its name.
        self.label_column = 'label' if 'label' not in self.columns else 'curation_label'
        self.columns.insert(1, self.label_column)

        # Create Clustering and ClusterMeta.
        # Load the cached spikes_per_cluster array.
        spc = context.load('spikes_per_cluster') if context else None
        self.clustering = (clustering_factory or Clustering)(
            spike_clusters, spikes_per_cluster=spc, new_cluster_id=new_cluster_id
        )

        # Cache the spikes_per_cluster array.
        self._save_spikes_per_cluster()

        # Create the ClusterMeta instance.
        self.cluster_meta = (cluster_meta_factory or create_cluster_meta)(
            cluster_groups or {}, self.cluster_labels
        )

        # Create the GlobalHistory instance.
        self._global_history = GlobalHistory(
            process_ups=_process_ups,
            restore_context=self._restore_history_context,
        )

        # Create The Action Creator instance.
        self.action_creator = ActionCreator(self)
        connect(self._on_action, event='action', sender=self.action_creator)

        # Log the actions.
        connect(self._log_action, event='cluster', sender=self.clustering)
        connect(self._log_action_meta, event='cluster', sender=self.cluster_meta)

        # Raise supervisor.cluster
        @connect(event='request_undo_state', sender=self.clustering)
        def on_request_cluster_metadata(sender, up):
            # Clustering has updated assignments, but metadata inheritance has
            # not run yet. Retain only the affected units, including explicit
            # default values that inheritance must not overwrite during undo.
            return {
                '_phy_cluster_metadata_before': {
                    int(unit): {
                        field: deepcopy(self.cluster_meta.get(field, unit))
                        for field in self.cluster_meta.fields
                    }
                    for unit in up.deleted
                }
            }

        @connect(sender=self.clustering)
        def on_cluster(sender, up):
            # NOTE: update the cluster meta of new clusters, depending on the values of the
            # ancestor clusters. In case of a conflict between the values of the old clusters,
            # the largest cluster wins and its value is set to its descendants.
            before = None
            if up.history == 'undo':
                before = next(
                    (
                        state['_phy_cluster_metadata_before']
                        for state in up.undo_state or ()
                        if isinstance(state, dict) and '_phy_cluster_metadata_before' in state
                    ),
                    None,
                )
            if before is not None:
                for unit in up.added:
                    if unit in before:
                        for field, default in self.cluster_meta._fields.items():
                            self.cluster_meta.set(
                                field, [unit], before[unit].get(field, default), add_to_stack=False
                            )
            elif up.get('restored_metadata') is not None:
                restored = up.restored_metadata
                for field in set(self.cluster_meta.fields) | set(restored):
                    if field not in self.cluster_meta.fields:
                        self.cluster_meta.add_field(field)
                    for unit in up.added:
                        self.cluster_meta.set(
                            field, [unit], restored.get(field, {}).get(unit), add_to_stack=False
                        )
            elif up.get('clear_metadata'):
                for field in self.cluster_meta.fields:
                    self.cluster_meta.set(field, up.added, None, add_to_stack=False)
            elif up.added:
                self.cluster_meta.set_from_descendants(
                    up.descendants, largest_old_cluster=up.largest_old_cluster
                )
            emit('cluster', self, up)

        @connect(sender=self.cluster_meta)  # noqa
        def on_cluster(sender, up):  # noqa
            emit('cluster', self, up)

        connect(self._save_new_cluster_id, event='cluster', sender=self)

        self._is_busy = False

    # Internal methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _validate_n_similar_clusters_to_select(value):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError('n_similar_clusters_to_select must be a positive integer.')
        value = int(value)
        if value <= 0:
            raise ValueError('n_similar_clusters_to_select must be a positive integer.')
        return value

    @staticmethod
    def _validate_skip_masked_clusters(value):
        if not isinstance(value, bool):
            raise ValueError('skip_masked_clusters must be a boolean.')
        return value

    def _save_spikes_per_cluster(self):
        """Cache on the disk the dictionary with the spikes belonging to each cluster."""
        if not self.context:
            return
        self.context.save('spikes_per_cluster', self.clustering.spikes_per_cluster, kind='pickle')

    def _log_action(self, sender, up):
        """Log the clustering action (merge, split)."""
        if sender != self.clustering:
            return
        if up.history:
            logger.info(f'{up.history.title()} cluster assign.')
        elif up.description == 'merge':
            logger.info('Merge clusters %s to %s.', ', '.join(map(str, up.deleted)), up.added[0])
        else:
            logger.info('Assigned %s spikes.', len(up.spike_ids))

    def _log_action_meta(self, sender, up):
        """Log the cluster meta action (move, label)."""
        if sender != self.cluster_meta:
            return
        if up.history:
            logger.info(f'{up.history.title()} move.')
        else:
            logger.info(
                'Change %s for clusters %s to %s.',
                up.description,
                ', '.join(map(str, up.metadata_changed)),
                up.metadata_value,
            )

        # Skip cluster metadata other than groups.
        if up.description != 'metadata_group':
            return

    def _save_new_cluster_id(self, sender, up):
        """Save the new cluster id on disk, knowing that cluster ids are unique for
        easier cache consistency."""
        new_cluster_id = self.clustering.new_cluster_id()
        if self.context:
            logger.log(5, 'Save the new cluster id: %d.', new_cluster_id)
            self.context.save('new_cluster_id', {'new_cluster_id': new_cluster_id})

    def _save_gui_state(self, gui):
        """Save the GUI state with the cluster view and similarity view."""
        if self.selection.state.is_merge_mode:
            self._cancel_merge_mode()
        gui.state.update_view_state(self.cluster_view, self.cluster_view.state)
        self._table_column_orders = {
            'cluster': self.cluster_view.column_order(),
            'similarity': self.similarity_view.column_order(),
            'merge': self.merge_view.column_order() if self.merge_view is not None else [],
        }
        gui.state['table_column_orders'] = self._table_column_orders
        gui.state['n_similar_clusters_to_select'] = self.n_similar_clusters_to_select
        gui.state['skip_masked_clusters'] = self.skip_masked_clusters
        gui.state['skip_masked_similar'] = self.skip_masked_similar

        # Compatibility no-op on the native table implementation.
        self.cluster_view.clear_temporary_files()
        self.similarity_view.clear_temporary_files()
        if self._merge_close_callback is not None:
            unconnect(self._merge_close_callback)
            self._merge_close_callback = None
        self._dispose_merge_view()
        self._close_similarity_worker()
        # The GUI is closing and Qt will destroy its native QObject. Do not retain the
        # corresponding Python wrapper until interpreter shutdown.
        self.gui = None

    def _get_similar_clusters(self, sender, cluster_id, *, allow_defer=True):
        """Return the clusters similar to a given cluster."""
        if (
            allow_defer
            and self._uses_background_similarity()
            and sender._collecting_background_rank
        ):
            return _DeferredSimilarity(
                partial(self._get_similar_clusters, sender, cluster_id, allow_defer=False)
            )
        sim = self.similarity(cluster_id) or []
        # Only keep existing clusters.
        clusters_set = set(self.clustering.cluster_ids)
        return SimilarityRows(
            [dict(self.get_cluster_info(c), similarity=s) for c, s in sim if c in clusters_set],
            score_candidates=getattr(self.similarity, 'score_candidates', None),
        )

    def _uses_background_similarity(self):
        if self._background_similarity is None:
            return False
        provider, scorer, _ = self._background_similarity
        return (
            self.similarity is provider and getattr(provider, 'score_candidates', None) is scorer
        )

    @property
    def _similarity_pending(self):
        return self._similarity_worker is not None and self._similarity_worker.pending

    def _selection_waits_for_similarity(self):
        self.cluster_view.debouncer.flush()
        return self._similarity_pending

    def _close_similarity_worker(self):
        if self._similarity_worker is not None:
            self.similarity_view._cancel_selection_after_rank()
            self._similarity_worker.close()
            self._similarity_worker = None

    def _reset_similarity(self, cluster_ids, reference_id=None, *, for_navigation=False):
        if self._similarity_pending:
            self.similarity_view.dock.set_status('')
        if self._similarity_worker is not None:
            self._similarity_worker.cancel()
        self.similarity_view._cancel_selection_after_rank()
        self.similarity_view._pending_scroll = None
        if self._uses_background_similarity():
            request = partial(self._rank_similarity, for_navigation=for_navigation)
            self.similarity_view._reset(
                cluster_ids, reference_id=reference_id, request_rank=request
            )
        else:
            self.similarity_view.reset(cluster_ids, reference_id=reference_id)

    def _similarity_cluster_info(self, cluster_id):
        return self.get_cluster_info(cluster_id)

    def _rank_similarity(self, seeds, reference_id, *, for_navigation):
        if self._similarity_worker is None:
            self._similarity_worker = self._background_similarity[2]()
        worker, view = self._similarity_worker, self.similarity_view
        snapshot = worker.snapshot(self.clustering)
        if for_navigation:
            # Compound curation commands must capture the final selection in history.
            ranked = worker.rank_for_navigation(snapshot, seeds)
            view._set_ranked_rows(ranked, self._similarity_cluster_info, singleton=len(seeds) == 1)
            return

        seed_set = set(seeds)
        view.dock.set_status('Ranking similar clusters…')

        def publish(future):
            state = self.selection.state
            if self.gui is None or view is not self.similarity_view:
                return
            if (
                not self._uses_background_similarity()
                or state.reference_id != reference_id
                or set(state.merge_ids) != seed_set
                or tuple(self.cluster_view.get_selected_ids()) != state.cluster_ids
                or not worker.matches(self.clustering, snapshot)
            ):
                view._cancel_selection_after_rank()
                view._pending_scroll = None
                view.dock.set_status('')
                return
            try:
                ranked = future.result()
                view._set_ranked_rows(
                    ranked, self._similarity_cluster_info, singleton=len(seeds) == 1
                )
            except Exception:
                logger.exception('Could not rank bounded template similarity.')
                view.dock.set_status('Similarity unavailable')
                view._cancel_selection_after_rank()
                return
            view.set_selected_ids(state.similar_ids)
            if view._pending_scroll is not None:
                view.table_view.verticalScrollBar().setValue(view._pending_scroll)
                view._pending_scroll = None
            view.dock.set_status(f'similar clusters: {", ".join(map(str, state.similar_ids))}')
            view._apply_selection_after_rank()

        worker.request(snapshot, seeds, publish)

    @staticmethod
    def _table_workflow_state(view):
        """Capture lightweight native-table context used by Merge cancellation."""
        return {
            'sort': tuple(view._current_sort) if view._current_sort else None,
            'filter': view._filter_text,
            'scroll': (
                view._pending_scroll
                if isinstance(view, SimilarityView) and view._pending_scroll is not None
                else view.table_view.verticalScrollBar().value()
            ),
        }

    def _workflow_context(self):
        return {
            'cluster': self._table_workflow_state(self.cluster_view),
            'similarity': self._table_workflow_state(self.similarity_view),
        }

    @staticmethod
    def _restore_table_workflow_state(view, state):
        if not state:
            return
        sort = state.get('sort')
        if sort:
            view.sort_by(*sort)
        view.filter(state.get('filter', ''))
        view.table_view.verticalScrollBar().setValue(state.get('scroll', 0))

    def _restore_workflow_context(self, context):
        if not context:
            return
        self._suspend_presentation_order_sync = True
        try:
            self._restore_table_workflow_state(self.cluster_view, context.get('cluster'))
            self._restore_table_workflow_state(self.similarity_view, context.get('similarity'))
            if self._similarity_pending and context.get('similarity'):
                self.similarity_view._pending_scroll = context['similarity'].get('scroll', 0)
        finally:
            self._suspend_presentation_order_sync = False

    def get_cluster_info(self, cluster_id, exclude=()):
        """Return the data associated to a given cluster."""
        out = {'id': cluster_id}
        if cluster_id in self.parent_origins:
            out['parent_origin'] = f'was {self.parent_origins[cluster_id]}'
        # Cluster metrics.
        for key, func in self.cluster_metrics.items():
            out[key] = func(cluster_id)
        # Cluster meta.
        for key in self.cluster_meta.fields:
            # includes group
            out[key] = self.cluster_meta.get(key, cluster_id)
        out['is_masked'] = _is_group_masked(out.get('group'))
        out[self.label_column] = _group_label(out.get('group'))
        return {k: v for k, v in out.items() if k not in exclude}

    def _create_views(self, gui=None, sort=None):
        """Create the cluster view and similarity view."""

        sort = sort or self._sort  # comes from either the GUI state or constructor

        # Create the cluster view.
        self.cluster_view = ClusterView(
            gui,
            data=self.cluster_info,
            columns=self.columns + ['parent_origin'],
            sort=sort,
            skip_masked=self.skip_masked_clusters,
        )
        # Update the action flow and similarity view when selection changes.
        connect(self._clusters_selected, event='select', sender=self.cluster_view)
        connect(self._table_order_changed, event='table_sort', sender=self.cluster_view)
        connect(self._table_order_changed, event='table_filter', sender=self.cluster_view)
        connect(
            self._transfer_row_on_right_click,
            event='row_right_click',
            sender=self.cluster_view,
        )

        # Create the similarity view.
        self.similarity_view = SimilarityView(
            gui,
            columns=self.columns + ['parent_origin', 'similarity'],
            sort=('similarity', 'desc'),
            skip_masked=self.skip_masked_similar,
        )
        self.similarity_view._live_cluster_ids = lambda: self.clustering.cluster_ids
        if self._background_similarity is not None:
            self.similarity_view._selection_waits_for_rank = self._selection_waits_for_similarity
        connect(
            self._get_similar_clusters,
            event='request_similar_clusters',
            sender=self.similarity_view,
        )
        connect(self._similar_selected, event='select', sender=self.similarity_view)
        connect(self._table_order_changed, event='table_sort', sender=self.similarity_view)
        connect(self._table_order_changed, event='table_filter', sender=self.similarity_view)
        connect(
            self._transfer_row_on_right_click,
            event='row_right_click',
            sender=self.similarity_view,
        )

        # Change the state after every clustering action, according to the action flow.
        connect(self._after_action, event='cluster', sender=self)

    def _ensure_merge_view(self, state=None):
        """Create and connect the dataset-scoped Merge View at most once."""
        if self.merge_view is not None:
            return self.merge_view
        state = state or self.selection.state
        data = [self.get_cluster_info(cluster_id) for cluster_id in state.merge_ids]
        self.merge_view = MergeView(self.gui, data=data, columns=self.columns + ['parent_origin'])
        saved_order = self._table_column_orders.get('merge', ())
        order = [
            column
            for column in saved_order or self.merge_view.columns
            if column != 'parent_origin'
        ]
        if 'id' not in order:
            order.insert(0, 'id')
        order.insert(order.index('id') + 1, 'parent_origin')
        self.merge_view.set_column_order(order)
        self.merge_view._reference_id = state.reference_id
        self.merge_view.configure_cluster_drag_drop(
            'merge', accepted_roles=('merge', 'similarity'), drag_selected_rows=False
        )
        self.similarity_view.configure_cluster_drag_drop(
            'similarity', accepted_roles=('merge',), drag_selected_rows=True
        )
        connect(
            self._transfer_row_on_right_click,
            event='row_right_click',
            sender=self.merge_view,
        )
        connect(self._on_cluster_drop, event='cluster_drop', sender=self.merge_view)
        connect(self._on_cluster_drop, event='cluster_drop', sender=self.similarity_view)
        self.gui.add_view(self.merge_view, position='left', closable=True, persistent=True)
        self.gui.splitDockWidget(self.cluster_view.dock, self.merge_view.dock, Qt.Vertical)
        self.merge_view.dock.add_button(
            name='cancel_merge_mode',
            text='Cancel Merge Mode',
            callback=lambda checked: self.toggle_merge_mode(),
        )
        self.merge_view.dock.add_button(
            name='exclude_merge_row',
            text='Exclude current row',
            callback=lambda checked: self._exclude_current_merge_row(),
        )
        return self.merge_view

    def _exclude_current_merge_row(self):
        row = self.merge_view._row_for_proxy_index(self.merge_view.table_view.currentIndex())
        if row is not None:
            self.deselect_from_merge((int(row['id']),))

    def _show_merge_view(self, state=None):
        """Reveal the persistent Merge View for the active workspace."""
        view = self._ensure_merge_view(state)
        was_hidden = view.dock.isHidden()
        self.similarity_view.configure_cluster_drag_drop(
            'similarity', accepted_roles=('merge',), drag_selected_rows=True
        )
        view.dock.show()
        if was_hidden and self._merge_dock_state is not None:
            dock_state = self._merge_dock_state
            if dock_state['floating']:
                view.dock.setFloating(True)
                view.dock.restoreGeometry(dock_state['geometry'])
            elif not view.dock.isFloating():
                size = dock_state['size']
                self.gui.resizeDocks((view.dock,), (size.width(),), Qt.Horizontal)
                self.gui.resizeDocks((view.dock,), (size.height(),), Qt.Vertical)
        return view

    def _hide_merge_view(self):
        """Hide Merge View without releasing its stable dock identity or callbacks."""
        if self.merge_view is not None and not self.merge_view.dock.isHidden():
            dock = self.merge_view.dock
            self._merge_dock_state = {
                'floating': dock.isFloating(),
                'geometry': dock.saveGeometry(),
                'size': dock.size(),
            }
            dock.hide()
        self.similarity_view.configure_cluster_drag_drop(None)

    def _dispose_merge_view(self):
        """Release the persistent Merge View during GUI shutdown."""
        view = self.merge_view
        if view is None:
            return
        self._disconnect_merge_view_events(view)
        unconnect(view.dock)
        if self.gui is not None and view in self.gui.views:
            self.gui._views.remove(view)
        view.dock.close()
        self.similarity_view.configure_cluster_drag_drop(None)
        self.merge_view = None

    def _reset_cluster_view(self):
        """Recreate the cluster view."""
        logger.debug('Reset the cluster view.')
        self.cluster_view._reset_table(
            data=self.cluster_info, columns=self.columns + ['parent_origin'], sort=self._sort
        )

    def _clusters_added(self, cluster_ids):
        """Update the cluster and similarity views when new clusters are created."""
        logger.log(5, 'Clusters added: %s', cluster_ids)
        data = [self.get_cluster_info(cluster_id) for cluster_id in cluster_ids]
        self.cluster_view.add(data)
        self.similarity_view.add(data)

    def _clusters_removed(self, cluster_ids):
        """Update the cluster and similarity views when clusters are removed."""
        logger.log(5, 'Clusters removed: %s', cluster_ids)
        self.cluster_view.remove(cluster_ids)
        self.similarity_view.remove(cluster_ids)

    def _clusters_added_and_removed(self, added, removed):
        """Apply one atomic table mutation for a clustering update."""
        logger.log(5, 'Clusters added: %s; removed: %s', added, removed)
        data = [self.get_cluster_info(cluster_id) for cluster_id in added]
        self.cluster_view.add_remove(data, removed)
        self.similarity_view.add_remove([] if self._similarity_pending else data, removed)
        if self.merge_view is not None:
            self.merge_view.add_remove(data, removed)

    def _cluster_metadata_changed(self, field, cluster_ids):
        """Update the cluster and similarity views when clusters metadata is updated."""
        data = []
        for cluster_id in cluster_ids:
            group = self.cluster_meta.get('group', cluster_id)
            data.append(
                {
                    'id': cluster_id,
                    field: self.cluster_meta.get(field, cluster_id),
                    'group': group,
                    'is_masked': _is_group_masked(group),
                    self.label_column: _group_label(group),
                }
            )
        self.cluster_view.change(data)
        self.similarity_view.change(data)
        if self.merge_view is not None:
            self.merge_view.change(data)

    def _clusters_selected(self, sender, obj, **kwargs):
        """When clusters are selected in the cluster view, register the action in the history
        stack, update the similarity view, and emit the global supervisor.select event unless
        update_views is False."""
        if sender != self.cluster_view:
            return
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster selection is unavailable in Merge mode.')
            return
        if obj.get('revision') not in (None, sender._selection_revision):
            logger.debug('Ignoring stale Cluster View selection revision.')
            return
        cluster_ids = obj['selected']
        next_cluster = obj['next']
        kwargs = dict(obj.get('kwargs', {}))
        mutation = kwargs.pop('_selection_mutation', None)
        kwargs.pop('_selection_mutations', None)
        if mutation is not None:
            cluster_ids = list(mutation.after_ids)
        logger.debug('Clusters selected: %s (%s)', cluster_ids, next_cluster)
        change = self.selection.set_normal_selection(cluster_ids)
        change = self._set_table_presentation_order(change)
        self.task_logger.log(self.cluster_view, 'select', cluster_ids, output=obj)
        # Reset candidates for the newly selected reference without emitting.
        self._reset_similarity(cluster_ids, reference_id=change.after.reference_id)
        self.similarity_view.set_selected_ids(())
        self._update_selection_colors()
        self._project_merge_view()
        # Emit supervisor.select event unless update_views is False. This happens after
        # a merge event, where the views should not be updated after the first cluster_view.select
        # event, but instead after the second similarity_view.select event.
        if kwargs.pop('update_views', True):
            emit('select', self, self.selected, **kwargs)
        if cluster_ids:
            self.cluster_view.scroll_to(cluster_ids[-1])
        self.cluster_view.dock.set_status(f'clusters: {", ".join(map(str, cluster_ids))}')

    def _similar_selected(self, sender, obj):
        """When clusters are selected in the similarity view, register the action in the history
        stack, and emit the global supervisor.select event."""
        if sender != self.similarity_view:
            return
        if self._similarity_pending:
            return
        if obj.get('revision') not in (None, sender._selection_revision):
            logger.debug('Ignoring stale Similarity View selection revision.')
            return
        similar = obj['selected']
        next_similar = obj['next']
        kwargs = dict(obj.get('kwargs', {}))
        mutation = kwargs.pop('_selection_mutation', None)
        mutations = kwargs.pop('_selection_mutations', None)
        if mutation is None:
            intent = SelectionIntent.CLEAR if not similar else SelectionIntent.REPLACE
            mutation = SelectionMutation.create(intent, self.selection.state.similar_ids, similar)
        else:
            similar = list(mutation.after_ids)
        logger.debug('Similar clusters selected: %s (%s)', similar, next_similar)
        self.selection.apply_similarity_mutations(
            mutations or (mutation,), self._presentation_order_from_tables
        )
        self._update_selection_colors()
        self._project_merge_view()
        self.task_logger.log(self.similarity_view, 'select', similar, output=obj)
        emit('select', self, self.selected, **kwargs)
        if similar:
            self.similarity_view.scroll_to(similar[-1])
        self.similarity_view.dock.set_status(f'similar clusters: {", ".join(map(str, similar))}')

    @staticmethod
    def _ids_in_table_order(view, cluster_ids, previous_order=()):
        """Return visible selected IDs followed by hidden IDs in prior presentation order."""
        cluster_ids = tuple(cluster_ids)
        selected = set(cluster_ids)
        visible = [cluster_id for cluster_id in view.get_ids() if cluster_id in selected]
        visible_set = set(visible)
        hidden = [
            cluster_id
            for cluster_id in previous_order
            if cluster_id in selected and cluster_id not in visible_set
        ]
        hidden_set = set(hidden)
        # New role IDs may not yet occur in the previous presentation while a
        # table selection is being applied. They are visible in normal use;
        # retain any exceptional hidden IDs rather than dropping membership.
        hidden.extend(
            cluster_id
            for cluster_id in cluster_ids
            if cluster_id not in visible_set and cluster_id not in hidden_set
        )
        return tuple(visible) + tuple(hidden)

    def _presentation_order_from_tables(self, state, similar_ids=None):
        """Return the active roles in table order without changing their membership."""
        similar_ids = self._ids_in_table_order(
            self.similarity_view,
            state.similar_ids if similar_ids is None else similar_ids,
            state.presentation_order,
        )
        if state.is_merge_mode:
            return state.merge_ids + similar_ids
        cluster_ids = self._ids_in_table_order(
            self.cluster_view, state.cluster_ids, state.presentation_order
        )
        return tuple(
            dict.fromkeys(
                (
                    *((state.reference_id,) if state.reference_id is not None else ()),
                    *cluster_ids,
                    *similar_ids,
                )
            )
        )

    def _set_table_presentation_order(self, change):
        """Apply the current table ordering through the presentation-only transition."""
        presentation_order = self._presentation_order_from_tables(change.after)
        normalized = self.selection.set_presentation_order(presentation_order)
        return SelectionChange.create(change.before, normalized.after)

    def _table_order_changed(self, sender, row_ids):
        """Keep scientific-view order synchronized with selected table rows."""
        if self._suspend_presentation_order_sync:
            return
        if sender is self.cluster_view and self.selection.state.is_merge_mode:
            return
        state = self.selection.state
        change = self._set_table_presentation_order(SelectionChange.create(state, state))
        if not change.presentation_changed:
            return
        self._apply_selection_change(change, refresh_similarity=False)

    def _update_selection_colors(self):
        """Project stable selection-color positions into all workflow tables."""
        state = self.selection.state
        color_indices = state.color_indices
        self.cluster_view.set_selected_index_mapping(color_indices)
        self.similarity_view.set_selected_index_mapping(color_indices)
        if self.merge_view is not None:
            self.merge_view.set_selected_index_mapping(color_indices)

    def _project_merge_view(self):
        state = self.selection.state
        if self.merge_view is None or not state.is_merge_mode:
            return
        self.merge_view._reference_id = state.reference_id
        data = [self.get_cluster_info(cluster_id) for cluster_id in state.merge_ids]
        self.merge_view.set_merge_ids(state.merge_ids, data, state.color_indices)
        self.merge_view.dock.set_status(self._merge_status_text())

    def _merge_status_text(self):
        state = self.selection.state
        staged = len(state.merge_ids)
        similar = len(state.similar_ids)
        keys = self._active_merge_proposition_keys()
        source = (
            f' — {len(keys)} PROPOSITIONS'
            if len(keys) > 1
            else f' — PROPOSITION {keys[0]}'
            if keys
            else ''
        )
        return (
            f'MERGE MODE{source} — {staged} staged + {similar} selected similar '
            f'= {staged + similar} clusters'
        )

    def _proposition_rows(self):
        """Project durable propositions and current live-cluster validity for the view."""
        if self.merge_propositions is None:
            return []
        self._project_proposition_state()
        catalog = self.merge_propositions.catalog
        live_ids = set(catalog.live_unit_ids)
        active_keys = set(self._active_merge_proposition_keys())
        rows = []
        for entry in catalog.entries:
            proposition = entry.proposition
            key = entry.key or f'invalid:{entry.index}'
            catalog_status = (
                catalog.status_for(key) if entry.key is not None else PropositionStatus.INVALID
            )
            status = 'active' if key in active_keys else catalog_status.value
            unit_ids = proposition.unit_ids if proposition is not None else ()
            rows.append(
                {
                    'key': key,
                    'display_id': f'P{entry.index + 1}',
                    'unit_ids': unit_ids,
                    'status': status,
                    'catalog_status': catalog_status.value,
                    'reason': entry.invalid_reason
                    or (catalog.reason_for(key) if entry.key is not None else None),
                    'new_unit_id': proposition.new_unit_id if proposition is not None else None,
                    'can_review': catalog_status is PropositionStatus.PENDING,
                    'can_reject': catalog_status is PropositionStatus.PENDING,
                    'can_skip': catalog_status is PropositionStatus.PENDING,
                    'can_reset': catalog_status
                    in {
                        PropositionStatus.ACCEPTED,
                        PropositionStatus.ACCEPTED_MODIFIED,
                        PropositionStatus.REJECTED,
                    }
                    and set(unit_ids) <= live_ids,
                }
            )
        return rows

    def _active_merge_proposition_key(self):
        state = self.selection.state
        if state.is_merge_mode and state.merge is not None:
            return state.merge.proposition_id
        return None

    def _active_merge_proposition_keys(self):
        state = self.selection.state
        return state.merge.proposition_ids if state.is_merge_mode and state.merge else ()

    def _update_proposition_actions(self):
        """Keep proposition shortcuts aligned with the current queue state."""
        if self.select_actions is None:
            return
        names = {
            'next_merge_proposition',
            'previous_merge_proposition',
            'reject_merge_proposition',
            'reset_merge_proposition',
        }
        if not names <= set(self.select_actions._actions_dict):
            return
        view = self.merge_propositions_view
        current = self._active_merge_proposition_key() or (
            view.current_key if view is not None else None
        )
        actionable = view.actionable_keys() if view is not None else ()
        can_navigate = any(key != current for key in actionable) or (
            current is None and bool(actionable)
        )
        can_reject = bool(
            view is not None
            and current is not None
            and self._active_merge_proposition_key() == current
            and len(self._active_merge_proposition_keys()) == 1
            and view.can_trigger('reject')
        )
        can_reset = bool(
            view is not None
            and not self.selection.state.is_merge_mode
            and len(view.selected_keys) == 1
            and view.can_trigger('reset')
        )
        enabled = {
            'next_merge_proposition': can_navigate,
            'previous_merge_proposition': can_navigate,
            'reject_merge_proposition': can_reject,
            'reset_merge_proposition': can_reset,
        }
        for name, value in enabled.items():
            (self.select_actions.enable if value else self.select_actions.disable)(name)

    def _project_proposition_state(self):
        if self.merge_propositions is None:
            return
        kwargs = {}
        if self.parent_lineage is not None and not hasattr(self, 'session'):
            controlled, current = self.parent_lineage.proposition_retirements()
            retired = {
                unit: value
                for unit, value in self.merge_propositions.catalog.retired_units.items()
                if value['operation'] != 'restore_parents' and unit not in controlled
            }
            retired.update(current)
            kwargs = {
                'retired_units': retired,
                'reassembled_results': self.parent_lineage.reassembled_results(
                    self.merge_propositions.catalog
                ),
            }
        self.merge_propositions.project_live_ids(self.clustering.cluster_ids, **kwargs)

    def _refresh_propositions(self):
        self._project_proposition_state()
        if self.merge_propositions_view is not None:
            self.merge_propositions_view.set_propositions(self._proposition_rows())
            active_keys = self._active_merge_proposition_keys()
            if active_keys:
                self.merge_propositions_view.select_keys(active_keys)
        self._update_proposition_actions()
        # Annotation subscribers must also see review-only changes, even when
        # selected cluster IDs (and therefore scientific view data) stay fixed.
        emit('merge_propositions_changed', self)

    def _apply_selection_change(
        self, change, callback=None, refresh_similarity=True, publish=True, sync_presentation=True
    ):
        """Project one complete controller transition and publish it atomically."""
        if sync_presentation:
            change = self._set_table_presentation_order(change)
        state = change.after
        cluster_payload = self.cluster_view.set_selected_ids(state.cluster_ids)
        if refresh_similarity or state.reference_id is None:
            self._reset_similarity(state.merge_ids, reference_id=state.reference_id)
        similar_payload = self.similarity_view.set_selected_ids(state.similar_ids)
        self._update_selection_colors()
        self._project_merge_view()
        self.task_logger.log(
            self.cluster_view,
            'select',
            list(state.cluster_ids),
            output=cluster_payload,
        )
        self.task_logger.log(
            self.similarity_view,
            'select',
            list(state.similar_ids),
            output=similar_payload,
        )
        if publish and change.render_changed:
            emit('select', self, list(state.presentation_order))
        if callback:
            self.cluster_view._schedule_callback(callback, state)

    def _set_merge_mode_ui(self, active):
        self.cluster_view._set_interaction_overlay(
            'CLUSTER VIEW DISABLED IN MERGE MODE\nPress V to re-enable it.' if active else None
        )
        if active:
            self.cluster_view.dock.set_status('MERGE MODE — Cluster View disabled')
        else:
            ids = self.selection.state.cluster_ids
            self.cluster_view.dock.set_status(f'clusters: {", ".join(map(str, ids))}')
        if self.actions is not None:
            can_redo_merge = False
            can_undo_proposition = False
            if active:
                can_undo_proposition = (
                    self._active_merge_proposition_key() is not None
                    or self._can_undo_parent_restore()
                ) and self._global_history.current_position > 0
                index = self._global_history.current_position + 1
                history = self._global_history._history
                can_redo_merge = index < len(history) and self._is_merge_history_context(
                    history[index].workflow_context
                )
            for name in self.actions._actions_dict:
                enabled = (
                    not active
                    or name == 'merge'
                    or (name == 'undo' and can_undo_proposition)
                    or (name == 'redo' and can_redo_merge)
                )
                (self.actions.enable if enabled else self.actions.disable)(name)
        if self.select_actions is not None:
            allowed = {
                'toggle_merge_mode',
                'select_first_similar',
                'select_previous_similar',
                'select_n_similar',
                'unselect_similar',
                'next',
                'previous',
                'skip_noise_and_mua',
                'skip_noise_and_mua_in_similar',
                'next_merge_proposition',
                'previous_merge_proposition',
                'reject_merge_proposition',
                'reset_merge_proposition',
            }
            for name in self.select_actions._actions_dict:
                (
                    self.select_actions.enable
                    if not active or name in allowed
                    else self.select_actions.disable
                )(name)
        self._update_proposition_actions()

    def _disconnect_merge_view_events(self, view):
        """Release event-registry references owned by the persistent Merge View."""
        unconnect(
            view,
            self._on_cluster_drop,
            self._transfer_row_on_right_click,
        )

    def _on_cluster_drop(self, sender, payload):
        """Translate generic table drops into Merge controller intents."""
        if not self.selection.state.is_merge_mode:
            return
        source = payload['source']
        cluster_ids = payload['cluster_ids']
        insertion = payload['insertion']
        if sender is self.merge_view and source is self.similarity_view:
            insertion = min(max(0, insertion), len(self.selection.state.merge_ids))
            self.add_to_merge(cluster_ids, insertion=insertion)
        elif sender is self.similarity_view and source is self.merge_view:
            self.remove_from_merge(cluster_ids)
        elif sender is self.merge_view and source is self.merge_view:
            current = self.selection.state.merge_ids
            removed_before = sum(
                current.index(cluster_id) < insertion for cluster_id in cluster_ids
            )
            adjusted = min(len(current) - len(cluster_ids), max(0, insertion - removed_before))
            self.reorder_merge(cluster_ids, adjusted)

    def _cancel_merge_mode(self, close_view=True):
        if not self.selection.state.is_merge_mode:
            return
        context = self.selection.state.merge.entry_snapshot.workflow_context
        change = self.selection.cancel_merge_mode()
        self._set_merge_mode_ui(False)
        # Rank the restored Cluster role. A background result will project the
        # restored Similarity selection and scroll position when it arrives.
        self._apply_selection_change(change, refresh_similarity=True, sync_presentation=False)
        self._restore_workflow_context(context)
        if close_view:
            self._hide_merge_view()

    def _restore_history_context(self, selection, workflow_context, direction):
        """Restore a curation snapshot after the associated data undo or redo."""
        if selection.is_merge_mode:
            self._ensure_merge_view(selection)
        change = self.selection.restore(selection)
        # Request the restored reference before projecting its table context.
        # Post-action candidates could include staged Merge IDs after undo.
        self._apply_selection_change(change, refresh_similarity=True, sync_presentation=False)
        if selection.is_merge_mode:
            self._set_merge_mode_ui(True)
            context = (
                workflow_context.get('tables')
                if self._is_merge_history_context(workflow_context)
                else selection.merge.entry_snapshot.workflow_context
            )
            self._restore_workflow_context(context)
            self._show_merge_view(selection)
        else:
            self._set_merge_mode_ui(False)
            self._hide_merge_view()
            if isinstance(workflow_context, dict) and workflow_context.get('mode') == 'post_merge':
                self._restore_workflow_context(workflow_context.get('tables'))
                if selection.cluster_ids:
                    self._reveal_cluster_result(selection.cluster_ids[-1])
        self._refresh_propositions()

    @staticmethod
    def _is_merge_history_context(context):
        return isinstance(context, dict) and context.get('mode') == 'merge'

    def _select_after_merge(
        self,
        up,
        selection_before,
        *,
        auto_select=False,
        next_similar=None,
    ):
        """Apply the settled post-merge selection from an explicit before snapshot."""
        similar_ids = ()
        if auto_select and selection_before is not None:  # pragma: no cover
            similar_ids = selection_before.similar_ids
            if set(up.deleted).intersection(similar_ids) and next_similar is not None:
                similar_ids = (next_similar,)
            reference_id = up.added[0]
            self._reset_similarity((reference_id,), reference_id=reference_id, for_navigation=True)
            visible = set(self.similarity_view.get_ids())
            similar_ids = tuple(cluster_id for cluster_id in similar_ids if cluster_id in visible)
        change = self.selection.set_normal_selection((up.added[0],), similar_ids)
        refreshed = (
            auto_select and selection_before is not None and self._uses_background_similarity()
        )
        self._apply_selection_change(change, refresh_similarity=not refreshed)

    def _finish_merge(self, up, selection_before):
        """Return a committed Merge workspace to its visible Cluster View result."""
        # A successful merge starts the quality-assignment phase. Clear any Cluster View filter
        # that could hide the result, while preserving the user's current sort.
        self.cluster_view.filter('')
        self._select_after_merge(up, selection_before)
        self._set_merge_mode_ui(False)
        self._hide_merge_view()
        self._reveal_cluster_result(up.added[0])

    def _reveal_cluster_result(self, merged_id):
        """Bring a merged Cluster View row into the center of the visible workflow."""
        self.cluster_view.dock.raise_()
        self.cluster_view.scroll_to(merged_id, center=True)

    def _select_after_split(self, up):
        """Select all clusters created by a split as one settled transition."""
        change = self.selection.set_normal_selection(tuple(up.added))
        self._apply_selection_change(change)

    def _select_after_move(self, selection_before, moved_cluster_ids):
        """Apply wizard navigation after metadata changes without task-log reconstruction."""
        if selection_before is None:
            return
        moved = set(moved_cluster_ids)
        cluster_ids = set(selection_before.cluster_ids)
        similar_ids = set(selection_before.similar_ids)
        refreshed = False

        if moved <= cluster_ids:
            next_clusters = self.cluster_view.selection_after_navigation()
            next_similar = ()
        elif moved <= similar_ids:
            next_clusters = selection_before.cluster_ids
            if self._similarity_pending:
                self._reset_similarity(
                    next_clusters, selection_before.reference_id, for_navigation=True
                )
                self.similarity_view.set_selected_ids(selection_before.similar_ids)
            next_similar = self.similarity_view.selection_after_navigation()
        else:
            next_clusters = self.cluster_view.selection_after_navigation()
            next_similar = ()
            if next_clusters:
                reference_id = next_clusters[0]
                self._reset_similarity(
                    next_clusters, reference_id=reference_id, for_navigation=True
                )
                refreshed = self._uses_background_similarity()
                next_similar = self.similarity_view.selection_after_navigation()

        change = self.selection.set_normal_selection(next_clusters, next_similar)
        self._apply_selection_change(change, refresh_similarity=not refreshed)

    def _transfer_row_on_right_click(self, sender, cluster_id):
        """Transfer exactly the secondary-clicked row to the opposite workflow role."""
        if sender is self.cluster_view:
            # The same secondary click opens the Cluster View context menu
            # (parent restoration). Cluster View has no transfer role in Merge
            # mode: never move a staged unit out of Merge from it. In Normal
            # mode the sole primary row cannot move; reject that silently rather
            # than reporting a transfer the curator did not ask for.
            self._settle_selection()
            state = self.selection.state
            if state.is_merge_mode or state.cluster_ids == (cluster_id,):
                logger.debug('Right-click on Cluster %s transfers nothing.', cluster_id)
                return
            self.transfer_to_similarity((cluster_id,))
        elif sender is self.merge_view:
            self.transfer_to_similarity((cluster_id,))
        elif sender is self.similarity_view:
            self.transfer_to_primary((cluster_id,))

    def _settle_selection(self, *, require_similarity=False):
        """Deliver table selections before capturing action targets or history."""
        if getattr(self, '_settling_selection', False):
            raise RuntimeError('Cannot mutate curation while selection observers are running.')
        self._settling_selection = True
        try:
            views = tuple(
                view
                for name in ('cluster_view', 'similarity_view')
                if (view := getattr(self, name, None)) is not None
            )
            for _ in range(32):
                # Primary selection resets invalidate old candidate operations first.
                for view in views:
                    view.debouncer.flush()
                if self._similarity_pending and (
                    require_similarity or self.similarity_view._selection_after_rank is not None
                ):
                    self._similarity_worker.finish_active()
                    continue
                if not any(view.debouncer.has_pending for view in views):
                    return
            raise RuntimeError('Selection observers did not settle before the curation action.')
        finally:
            self._settling_selection = False

    def _on_action(self, sender, name, *args):
        """Called when an action is triggered: enqueue and process the task."""
        assert sender == self.action_creator
        blocked_in_merge = {
            'split',
            'label',
            'move',
            'select',
            'sort',
            'filter',
            'clear_filter',
            'first',
            'last',
            'reset_wizard',
            'next_best',
            'previous_best',
            'undo',
        }
        if name == 'undo' and (
            self._active_merge_proposition_key() is not None or self._can_undo_parent_restore()
        ):
            blocked_in_merge.remove('undo')
        if self.selection.state.is_merge_mode and name in blocked_in_merge:
            logger.warning('Action `%s` is unavailable in Merge mode.', name)
            return
        # Ignore wizard navigation requests triggered while another selection task is still
        # being processed. This keeps an explicit select followed immediately by next()
        # from advancing two steps in one block cycle.
        if name == 'next' and self.task_logger._processing:
            return
        # The GUI should not be busy when calling a new action.
        if 'select' not in name and self._is_busy:
            logger.log(5, 'The GUI is busy, waiting before calling the action.')
            try:
                _block(lambda: not self._is_busy)
            except Exception:
                logger.warning('The GUI is busy, could not execute `%s`.', name)
                return
        if name in ('merge', 'split', 'label', 'move', 'undo', 'redo', 'save'):
            self._settle_selection()
        # Enqueue the requested action.
        self.task_logger.enqueue(self, name, *args)
        # Perform the action (which calls self.<name>(...)).
        self.task_logger.process()

    def _after_action(self, sender, up):
        """Called after an action: update the cluster and similarity views and update
        the selection."""
        # This is called once the action has completed. We update the tables.
        # Update the views with the old and new clusters.
        self._clusters_added_and_removed(up.added, up.deleted)
        self._cluster_metadata_changed(
            up.description.replace('metadata_', ''),
            up.metadata_changed,
        )
        if self.selection.state.is_merge_mode:
            self.task_logger.process()
            return
        # Table filtering or cluster removal may make projected rows disappear without a
        # selection event. Keep the authoritative role state synchronized before applying
        # the post-action navigation policy.
        cluster_ids = self.cluster_view.get_selected_ids()
        similar_ids = self.similarity_view.get_selected_ids()
        if self._similarity_pending:
            live = self.clustering.spikes_per_cluster
            similar_ids = [unit for unit in self.selection.state.similar_ids if unit in live]
        if tuple(cluster_ids) != self.selection.state.cluster_ids:
            self.selection.set_cluster_selection(cluster_ids)
        if self.selection.state.reference_id is None:
            self._reset_similarity(())
        if (
            self.selection.state.reference_id is not None
            and tuple(similar_ids) != self.selection.state.similar_ids
        ):
            self.selection.apply_similarity_mutation(
                SelectionMutation.create(
                    SelectionIntent.TOGGLE,
                    self.selection.state.similar_ids,
                    similar_ids,
                )
            )
        # After the action has finished, we process the pending actions,
        # like selection of new clusters in the tables.
        self.task_logger.process()

    def _selection_task_completed(self, task, output):
        """Reconcile navigation results that do not emit a table selection event."""
        sender, name, _, _ = task
        if output is not None or name not in ('next', 'previous'):
            return
        if sender == self.cluster_view:
            change = self.selection.set_normal_selection(())
            self._apply_selection_change(change)
        elif sender == self.similarity_view:
            self.selection.clear_similarity_selection()

    def _set_busy(self, busy):
        # If busy is the same, do nothing.
        if busy is self._is_busy:
            return
        self._is_busy = busy
        # Set the busy cursor.
        logger.log(5, f'GUI is {"" if busy else "not "}busy')
        set_busy(busy)
        # Let the cluster views know that the GUI is busy.
        self.cluster_view.set_busy(busy)
        self.similarity_view.set_busy(busy)
        if self.merge_view is not None:
            self.merge_view.set_busy(busy)
        if self.merge_propositions_view is not None:
            self.merge_propositions_view.set_busy(busy)
        # If the GUI is no longer busy, deliver the latest selection on the next timer tick.
        # Keeping this asynchronous avoids re-entering the task queue during a busy transition.
        if not busy:
            self.cluster_view.debouncer.stop_waiting(delay=0)

    # Selection actions
    # -------------------------------------------------------------------------

    def select(self, *cluster_ids, callback=None):
        """Select a list of clusters."""
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster selection is unavailable in Merge mode.')
            return
        # HACK: allow for `select(1, 2, 3)` in addition to `select([1, 2, 3])`
        # This makes it more convenient to select multiple clusters with
        # the snippet: `:c 1 2 3` instead of `:c 1,2,3`.
        if cluster_ids and isinstance(cluster_ids[0], (tuple, list)):
            cluster_ids = list(cluster_ids[0]) + list(cluster_ids[1:])
        # Remove non-existing clusters from the selection.
        # cluster_ids = self._keep_existing_clusters(cluster_ids)
        # Update the cluster view selection.
        self.cluster_view.select(cluster_ids, callback=callback)

    def _reject_cluster_action_in_merge_mode(self, name):
        if not self.selection.state.is_merge_mode:
            return False
        logger.warning('Action `%s` is unavailable in Merge mode.', name)
        return True

    # Cluster view actions
    # -------------------------------------------------------------------------

    def sort(self, column, sort_dir='desc'):
        """Sort the cluster view by a given column, in a given order (asc or desc)."""
        if self._reject_cluster_action_in_merge_mode('sort'):
            return
        self.cluster_view.sort_by(column, sort_dir=sort_dir)

    def filter(self, text):
        """Filter the clusters using a boolean expression on the column names."""
        if self._reject_cluster_action_in_merge_mode('filter'):
            return
        self.cluster_view.filter(text)

    def clear_filter(self):
        if self._reject_cluster_action_in_merge_mode('clear_filter'):
            return
        self.cluster_view.filter('')

    # Properties
    # -------------------------------------------------------------------------

    @property
    def cluster_info(self):
        """The cluster view table as a list of per-cluster dictionaries."""
        return [self.get_cluster_info(cluster_id) for cluster_id in self.clustering.cluster_ids]

    @property
    def shown_cluster_ids(self):
        """The sorted list of cluster ids as they are currently shown in the cluster view."""
        b = Barrier()
        self.cluster_view.get_ids(callback=b(1))
        b.wait()
        return b.result(1)[0][0]

    @property
    def state(self):
        """GUI state, with the cluster view and similarity view states."""
        sc = self.cluster_view.state
        ss = self.similarity_view.state
        return Bunch({'cluster_view': Bunch(sc), 'similarity_view': Bunch(ss)})

    def attach(self, gui):
        """Attach to the GUI."""

        self.gui = gui
        self._table_column_orders = dict(gui.state.get('table_column_orders', {}))

        saved_n_similar = gui.state.get(
            'n_similar_clusters_to_select', self.n_similar_clusters_to_select
        )
        try:
            self.n_similar_clusters_to_select = self._validate_n_similar_clusters_to_select(
                saved_n_similar
            )
        except ValueError:
            logger.warning(
                'Ignoring invalid saved n_similar_clusters_to_select value: %r.',
                saved_n_similar,
            )

        saved_skip_masked = gui.state.get('skip_masked_clusters', self.skip_masked_clusters)
        try:
            self.skip_masked_clusters = self._validate_skip_masked_clusters(saved_skip_masked)
        except ValueError:
            logger.warning(
                'Ignoring invalid saved skip_masked_clusters value: %r.',
                saved_skip_masked,
            )
        # Sessions saved before the switches were separate had one switch for both
        # lists: it becomes the initial similar-list switch.
        saved_skip_similar = gui.state.get(
            'skip_masked_similar',
            saved_skip_masked
            if 'skip_masked_clusters' in gui.state and isinstance(saved_skip_masked, bool)
            else self.skip_masked_similar,
        )
        try:
            self.skip_masked_similar = self._validate_skip_masked_clusters(saved_skip_similar)
        except ValueError:
            logger.warning(
                'Ignoring invalid saved skip_masked_similar value: %r.',
                saved_skip_similar,
            )

        # Make sure the selected field in cluster and similarity views are saved in the local
        # supervisor state, as this information is dataset-dependent.
        gui.state.add_local_keys(['ClusterView.selected'])

        # Create the cluster view and similarity view.
        self._create_views(
            gui=gui, sort=gui.state.get('ClusterView', {}).get('current_sort', None)
        )
        self.cluster_view.set_column_order(self._table_column_orders.get('cluster', ()))
        self.similarity_view.set_column_order(self._table_column_orders.get('similarity', ()))

        # Create the TaskLogger.
        self.task_logger = TaskLogger(
            cluster_view=self.cluster_view,
            similarity_view=self.similarity_view,
            supervisor=self,
        )

        connect(self._save_gui_state, event='close_accepted', sender=gui)

        @connect(event='close_view')
        def on_close_view(view, sender):
            if view is self.merge_view:
                self._cancel_merge_mode(close_view=False)

        self._merge_close_callback = on_close_view

        @connect(sender=self)
        def on_cluster(sender, up):
            self._is_dirty = True
            self._update_save_feedback()

        @connect(sender=gui)
        def on_default_actions_created(sender):
            self._update_save_feedback()

        self._update_save_feedback()

        gui.add_view(self.cluster_view, position='left', closable=False)
        gui.add_view(self.similarity_view, position='left', closable=False)
        if self.merge_propositions is not None and self.merge_propositions.catalog.entries:
            self.merge_propositions_view = MergePropositionsView(
                gui, data=self._proposition_rows()
            )
            gui.add_view(self.merge_propositions_view, position='left', closable=False)
            connect(
                self._activate_merge_proposition,
                event='activate_merge_proposition',
                sender=self.merge_propositions_view,
            )
            connect(
                self._activate_merge_propositions,
                event='activate_merge_propositions',
                sender=self.merge_propositions_view,
            )
            connect(
                self._review_merge_proposition,
                event='review_merge_proposition',
                sender=self.merge_propositions_view,
            )
            connect(
                self._reject_merge_proposition,
                event='reject_merge_proposition',
                sender=self.merge_propositions_view,
            )
            connect(
                self._reset_merge_proposition,
                event='reset_merge_proposition',
                sender=self.merge_propositions_view,
            )

        # Create all supervisor actions (edit and view menu).
        self.action_creator.attach(gui)
        self.actions = self.action_creator.edit_actions  # clustering actions
        self.select_actions = self.action_creator.select_actions
        self.view_actions = gui.view_actions
        self._update_proposition_actions()
        emit('attach_gui', self)

        # Call supervisor.save() when the save/ctrl+s action is triggered in the GUI.
        @connect(sender=gui)
        def on_request_save(sender):
            self.save()

        # Set the debouncer.
        self._busy = {}
        self._is_busy = False
        # Collect all busy events from the views, and sets the GUI as busy
        # if at least one view is busy.

        @connect
        def on_is_busy(sender, is_busy):
            self._busy[sender] = is_busy
            self._set_busy(any(self._busy.values()))

        @connect(event='closed', sender=gui)
        def on_close(e):
            # The event registry holds strong references to senders and callbacks.
            # Release every object owned by this attachment before Qt destroys its
            # widgets; otherwise deleted QWidget wrappers can survive until Python
            # interpreter shutdown and make Qt teardown nondeterministic.
            views = (
                self.cluster_view,
                self.similarity_view,
                self.merge_view,
                self.merge_propositions_view,
            )
            docks = tuple(view.dock for view in views if view is not None)
            unconnect(
                on_is_busy,
                self._merge_close_callback,
                gui,
                self,
                self.action_creator,
                self.clustering,
                self.cluster_meta,
                self.merge_propositions,
                *views,
                *docks,
            )
            self._merge_close_callback = None

        @connect(sender=self.cluster_view)
        def on_ready(sender):
            """Select the clusters from the cluster view state."""
            selected = gui.state.get('ClusterView', {}).get('selected', [])
            if selected:  # pragma: no cover
                self.cluster_view.select(selected)

    @property
    def selected_clusters(self):
        """Selected clusters in the cluster view only."""
        return list(self.selection.state.cluster_ids)

    @property
    def selected_similar(self):
        """Selected clusters in the similarity view only."""
        return list(self.selection.state.similar_ids)

    @property
    def selected_merge(self):
        """Clusters staged in Merge View, or an empty list in Normal mode."""
        state = self.selection.state
        return list(state.merge_ids) if state.is_merge_mode else []

    @property
    def selected(self):
        """Selected clusters in the cluster and similarity views."""
        return list(self.selection.state.presentation_order)

    @property
    def selection_color_indices(self):
        """Immutable mapping from cluster IDs to stable selected-color slots."""
        return self.selection.state.color_indices

    def n_spikes(self, cluster_id):
        """Number of spikes in a given cluster."""
        return len(self.clustering.spikes_per_cluster.get(cluster_id, []))

    # Clustering actions
    # -------------------------------------------------------------------------

    def merge(self, cluster_ids=None, to=None):
        """Merge the selected clusters."""
        self._settle_selection()
        merge_mode = self.selection.state.is_merge_mode
        task_logger_processing = bool(
            getattr(getattr(self, 'task_logger', None), '_processing', False)
        )
        if merge_mode and cluster_ids is not None and set(cluster_ids) != set(self.selected):
            logger.warning('An explicit merge cannot differ from the active Merge workspace.')
            return
        if cluster_ids is None:
            cluster_ids = self.selected
        cluster_ids = tuple(map(int, cluster_ids))
        if len(cluster_ids) <= 1:
            if merge_mode:
                logger.warning('Select at least one additional candidate before merging.')
            return
        selection_before = self.selection.snapshot()
        proposition_id = (
            selection_before.merge.proposition_id
            if merge_mode and selection_before.merge is not None
            else None
        )
        workflow_context = (
            {'mode': 'merge', 'tables': self._workflow_context()} if merge_mode else None
        )
        proposition_ids = selection_before.merge.proposition_ids if proposition_id else ()
        prepared_review = None
        review_before = None
        if proposition_id is not None:
            # Validate every review-side condition before changing spike assignments.
            # ``to`` is made explicit so the preflight result and clustering result
            # necessarily describe the same unit.
            to = int(self.clustering.new_cluster_id() if to is None else to)
            review_before = self.merge_propositions.snapshot()
            if len(proposition_ids) > 1:
                prepared_review = self.merge_propositions.prepare_accept_many(
                    proposition_ids, cluster_ids, to
                )
            else:
                prepared_review = self.merge_propositions.prepare_accept(
                    proposition_id, cluster_ids, to
                )
        elif to is not None:
            to = int(to)
        # Display-only observers must see source colors before cluster callbacks reset selection.
        emit('before_merge', self, cluster_ids)
        # A merge synchronously emits several related table mutations: metadata
        # inheritance, addition of the merged cluster, and removal of its
        # ancestors. Fit each attached table once after the complete operation
        # instead of rescanning every row after every intermediate mutation.
        with ExitStack() as stack:
            for table_name in ('cluster_view', 'similarity_view', 'merge_view'):
                table = getattr(self, table_name, None)
                if table is not None:
                    stack.enter_context(table.batch_update())
            out = self.clustering.merge(list(cluster_ids), to=to)
        if not task_logger_processing:
            if merge_mode:
                self._finish_merge(out, selection_before)
            else:
                self._select_after_merge(out, selection_before)
        controllers = [self.clustering]
        if proposition_id is not None:
            self.merge_propositions.commit_prepared(review_before, prepared_review)
            controllers.append(self.merge_propositions)
        self._refresh_propositions()
        if proposition_id is not None:
            self._set_merge_mode_ui(False)
            self._hide_merge_view()
            self.merge_propositions_view.select_keys(proposition_ids)
        self._global_history.action(
            *controllers,
            description='merge',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
            workflow_context=workflow_context,
            workflow_context_after={
                'mode': 'post_merge',
                'tables': self._workflow_context(),
            },
        )
        if self.selection.state.is_merge_mode:
            self._set_merge_mode_ui(True)
        return out

    @contextmanager
    def _parent_restore_transaction(self, target):
        """Roll back a failed restore without copying the recording's assignment vector."""
        clustering = self.clustering
        rows = clustering.spikes_per_cluster.get(target)
        if rows is None:
            raise ValueError('Choose a current merged unit.')
        spc, cluster_ids = dict(clustering._spikes_per_cluster), clustering._cluster_ids.copy()
        restored = dict(clustering._restored_partitions)
        allocator = clustering._new_cluster_id
        metadata = deepcopy(self.cluster_meta._data)
        histories = (clustering._undo_stack, self._global_history)
        history_states = [(list(h._history), h._index) for h in histories]
        selection, dirty = self.selection.snapshot(), self._is_dirty
        workflow = self._workflow_context() if self.gui is not None else None
        origins = dict(self.parent_origins)
        lineage = self.parent_lineage
        lineage_state = (
            (
                dict(lineage.records),
                dict(lineage.color_records),
                dict(lineage.origins),
                dict(lineage.restorations),
                set(lineage.known_merges),
            )
            if lineage is not None
            else None
        )
        try:
            yield
        except Exception:
            # Guarded bounded clustering permits writes while its outer semantic
            # transaction holds the mutation policy.
            clustering._spike_clusters[rows] = target
            clustering._spikes_per_cluster, clustering._cluster_ids = spc, cluster_ids
            clustering._restored_partitions = restored
            clustering._new_cluster_id = allocator
            self.cluster_meta._data = metadata
            for history, (items, index) in zip(histories, history_states):
                history._history, history._index = items, index
            self.selection.restore(selection)
            self.parent_origins = origins
            self._is_dirty = dirty
            if lineage_state is not None:
                (
                    lineage.records,
                    lineage.color_records,
                    lineage.origins,
                    lineage.restorations,
                    lineage.known_merges,
                ) = lineage_state
                # A refresh may have cached the temporary restored memberships
                # before the failure. Recompute against the rolled-back state.
                lineage._reassembly_cache = None
            if self.gui is not None:
                self._reset_cluster_view()
                self._restore_history_context(
                    selection, {'mode': 'post_merge', 'tables': workflow}, 'undo'
                )
                self._update_save_feedback()
            raise

    def restore_original_parents(self, target=None):
        """Restore all certified original components in one undoable Merge workspace."""
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            raise ValueError('Leave Merge mode before restoring another unit.')
        if target is None:
            if len(self.selected) != 1:
                raise ValueError('Select one merged unit to restore its parents.')
            target = self.selected[0]
        if self.parent_lineage is None:
            raise ValueError('Merge-parent lineage is unavailable.')
        groups, children, metadata = self.parent_lineage.original_partition(int(target))
        colors = self.parent_lineage.colors(target, groups)
        with self._parent_restore_transaction(target):
            return self._restore_parent_partition(target, groups, colors, children, metadata)

    def restore_parents_recursive(self, target=None, **kwargs):
        """Explicitly flatten the recorded ancestry in one undoable action."""
        return self.restore_parents(target, recursive=True, **kwargs)

    def earlier_parent_partitions(self, target, *, max_bytes=67108864):
        """Exact bounded choices from ordinary, complete recorded row partitions."""
        if self.parent_lineage is None:
            return []
        if len(self.parent_lineage.records) > 8192:
            return []
        rows = self.clustering.spikes_per_cluster.get(int(target))
        if rows is None or rows.nbytes * 4 > max_bytes:
            return []
        result = []
        for origin, groups in self.parent_lineage.records.items():
            if origin == target or sum(len(r) for r in groups.values()) != len(rows):
                continue
            if sum(r.nbytes for r in groups.values()) * 4 > max_bytes:
                continue
            candidate = np.sort(np.concatenate(list(groups.values())))
            if len(candidate) and np.any(candidate[1:] == candidate[:-1]):
                continue
            if np.array_equal(candidate, rows):
                result.append(
                    {
                        'node': int(origin),
                        'parents': [
                            {'unit': int(parent), 'count': len(group)}
                            for parent, group in groups.items()
                        ],
                    }
                )
        return sorted(result, key=lambda c: c['node'])

    def restore_earlier_parents(self, target, origin_node, **kwargs):
        """Apply an explicit exact earlier partition without changing normal parents."""
        if origin_node not in {c['node'] for c in self.earlier_parent_partitions(target)}:
            raise ValueError('Earlier partition has no exact certificate for this membership.')
        groups = self.parent_lineage.records[origin_node]
        return self.restore_parents(target, groups=groups, **kwargs)

    def restore_parents(
        self, target=None, *, groups=None, colors=None, new_cluster_ids=None, recursive=False
    ):
        """Restore immediate recorded merge components as real units in the Merge workspace.

        This is a new curation action; unrelated later edits are preserved.
        Explicit groups and IDs support validated bounded semantic commands.
        """
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            raise ValueError('Leave Merge mode before restoring another unit.')
        if target is None:
            if len(self.selected) != 1:
                raise ValueError('Select one merged unit to restore its parents.')
            target = self.selected[0]
        target = int(target)
        if groups is None:
            if self.parent_lineage is None:
                raise ValueError('Merge-parent lineage is unavailable.')
            groups = self.parent_lineage.parents(target, recursive=recursive)
        if colors is None and self.parent_lineage is not None:
            colors = self.parent_lineage.colors(target, groups)
        with self._parent_restore_transaction(target):
            return self._restore_parent_partition(target, groups, colors, new_cluster_ids)

    def _restore_parent_partition(
        self, target, groups, colors, new_cluster_ids, historical_metadata=None
    ):
        selection_before = self.selection.snapshot()
        workflow_before = self._workflow_context() if self.gui is not None else {}
        out = self.clustering.restore_partition(
            target,
            groups,
            new_cluster_ids=new_cluster_ids,
            historical_metadata=historical_metadata,
        )
        renamed = {c: p for c, p in out.parent_restore_origins.items() if c != p}
        self.parent_origins.update(renamed)
        if self.gui is not None and renamed:
            # Table rows were added by the clustering event, before the origins
            # were known; patch only the fresh IDs' original-ID cells.
            patches = [{'id': c, 'parent_origin': f'was {p}'} for c, p in renamed.items()]
            self.cluster_view.change(patches)
            self.similarity_view.change(patches)
        ordered = tuple(out.parent_restore_origins)
        bindings = {
            child: colors[parent]
            for child, parent in out.parent_restore_origins.items()
            if colors is not None and parent in colors
        }
        change = self.selection.enter_parent_restore(ordered, bindings, workflow_before)
        if self.gui is not None:
            self._show_merge_view(change.after)
            self._set_merge_mode_ui(True)
            self._apply_selection_change(change, refresh_similarity=True)
        self._global_history.action(
            self.clustering,
            description='restore_parents',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
            workflow_context={'mode': 'post_merge', 'tables': workflow_before},
            workflow_context_after={'mode': 'merge', 'tables': workflow_before},
        )
        self._refresh_propositions()
        self._is_dirty = True
        self._update_save_feedback()
        if self.gui is not None:
            self._set_merge_mode_ui(True)
        return out

    def split(self, spike_ids=None, spike_clusters_rel=0):
        """Make a new cluster out of the specified spikes."""
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            logger.warning('Split is unavailable in Merge mode.')
            return
        if spike_ids is None:
            # Concatenate all spike_ids returned by views who respond to request_split.
            spike_ids = emit('request_split', self)
            spike_ids = np.concatenate(spike_ids).astype(np.int64)
            assert spike_ids.dtype == np.int64
            assert spike_ids.ndim == 1
        if len(spike_ids) == 0:
            logger.warning("""No spikes selected, cannot split.""")
            return
        selection_before = self.selection.snapshot()
        task_logger = getattr(self, 'task_logger', None)
        out = self.clustering.split(spike_ids, spike_clusters_rel=spike_clusters_rel)
        if not getattr(task_logger, '_processing', False):
            self._select_after_split(out)
        self._refresh_propositions()
        self._global_history.action(
            self.clustering,
            description='split',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
        )
        return out

    # Move actions
    # -------------------------------------------------------------------------

    @property
    def fields(self):
        """List of all cluster label names."""
        return tuple(f for f in self.cluster_meta.fields if f not in ('group',))

    def get_labels(self, field):
        """Return the labels of all clusters, for a given label name."""
        return {c: self.cluster_meta.get(field, c) for c in self.clustering.cluster_ids}

    def label(self, name, value, cluster_ids=None):
        """Assign a label to some clusters."""
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster metadata changes are unavailable in Merge mode.')
            return
        if cluster_ids is None:
            cluster_ids = self.selected
        if not hasattr(cluster_ids, '__len__'):
            cluster_ids = [cluster_ids]
        if len(cluster_ids) == 0:
            return
        selection_before = self.selection.snapshot()
        self.cluster_meta.set(name, cluster_ids, value)
        self._global_history.action(
            self.cluster_meta,
            description=f'label:{name}',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
        )
        # Add column if needed.
        if name != 'group' and name not in self.columns:
            logger.debug('Add column %s.', name)
            self.columns.append(name)
            self._reset_cluster_view()

    def move(self, group, which):
        """Assign a cluster group to some clusters."""
        self._settle_selection()
        if which == 'all':
            which = self.selected
        elif which == 'best':
            which = self.selected_clusters
        elif which == 'similar':
            which = self.selected_similar
        if isinstance(which, int):
            which = [which]
        if not which:
            return
        _ensure_all_ints(which)
        logger.debug('Move %s to %s.', which, group)
        group = 'unsorted' if group is None else group
        self.label('group', group, cluster_ids=which)

    # Wizard actions
    # -------------------------------------------------------------------------

    # There are callbacks because the table API remains asynchronous for compatibility.

    def reset_wizard(self, callback=None):
        """Reset the wizard."""
        if self._reject_cluster_action_in_merge_mode('reset_wizard'):
            return
        self.cluster_view.first(callback=callback or partial(emit, 'wizard_done', self))

    def next_best(self, callback=None):
        """Select the next best cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('next_best'):
            return
        self.cluster_view.next(callback=callback or partial(emit, 'wizard_done', self))

    def previous_best(self, callback=None):
        """Select the previous best cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('previous_best'):
            return
        self.cluster_view.previous(callback=callback or partial(emit, 'wizard_done', self))

    def next(self, callback=None):
        """Select the next cluster in the similarity view."""
        if self._background_similarity is not None:
            self._settle_selection()
        if self._similarity_pending:
            self.similarity_view._schedule_callback(callback, None)
            return
        if self.selection.state.is_merge_mode:
            self.similarity_view.next(callback=callback or partial(emit, 'wizard_done', self))
        elif not self.selected_clusters:
            self.cluster_view.first(callback=callback or partial(emit, 'wizard_done', self))
        else:
            self.similarity_view.next(callback=callback or partial(emit, 'wizard_done', self))

    def previous(self, callback=None):
        """Select the previous cluster in the similarity view."""
        if self._background_similarity is not None:
            self._settle_selection()
        if self._similarity_pending:
            self.similarity_view._schedule_callback(callback, None)
            return
        self.similarity_view.previous(callback=callback or partial(emit, 'wizard_done', self))

    def unselect_similar(self, callback=None):
        """Select only the clusters in the cluster view."""
        change = self.selection.clear_similarity_selection()
        self._apply_selection_change(change, callback=callback)

    def toggle_merge_mode(self, callback=None):
        """Enter Merge mode, or cancel the active Merge workspace."""
        if self.selection.state.is_merge_mode:
            self._cancel_merge_mode()
            if callback:
                callback(self.selection.state)
            return self.selection.state
        self._settle_selection()
        if not self.selection.state.cluster_ids:
            logger.warning('Select at least one Cluster View row before entering Merge mode.')
            return
        change = self.selection.enter_merge_mode(self._workflow_context())
        self._show_merge_view()
        self._set_merge_mode_ui(True)
        self._apply_selection_change(change, callback=callback)
        return change.after

    @staticmethod
    def _proposition_shortcut_blocked_by_text_input():
        return isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit))

    def _merge_workflow_history_context(self):
        if not self.selection.state.is_merge_mode:
            return None
        return {'mode': 'merge', 'tables': self._workflow_context()}

    def _pending_proposition_relative_to(self, key, direction, ordered_keys=None):
        """Find another pending proposition in visible order, wrapping once."""
        view = self.merge_propositions_view
        if view is None:
            return None
        ordered = tuple(ordered_keys or view.visible_keys())
        if not ordered:
            return None
        if key in ordered:
            start = ordered.index(key)
        else:
            start = -1 if direction == 'next' else 0
        step = 1 if direction == 'next' else -1
        catalog = self.merge_propositions.catalog
        for offset in range(1, len(ordered) + 1):
            candidate = ordered[(start + step * offset) % len(ordered)]
            if candidate == key or catalog.entry_for(candidate) is None:
                continue
            if catalog.status_for(candidate) is PropositionStatus.PENDING:
                return candidate
        return None

    def _activate_merge_proposition(self, sender, key):
        """Replace any temporary Merge workspace with the clicked proposition."""
        active_key = self._active_merge_proposition_key()
        if self._active_merge_proposition_keys() == (key,):
            self.merge_propositions_view.select_key(key)
            return self.selection.state
        self.merge_propositions_view.select_key(key)
        self._project_proposition_state()
        catalog = self.merge_propositions.catalog
        if (
            catalog.entry_for(key) is None
            or catalog.status_for(key) is not PropositionStatus.PENDING
        ):
            if self.selection.state.is_merge_mode:
                self._cancel_merge_mode()
            self._refresh_propositions()
            self.merge_propositions_view.select_key(key)
            return
        proposition = catalog.entry_for(key).proposition
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            change = self.selection.switch_merge_proposition(key, proposition.unit_ids)
        else:
            change = self.selection.enter_merge_proposition(
                key, proposition.unit_ids, self._workflow_context()
            )
        self._show_merge_view()
        self._set_merge_mode_ui(True)
        self._apply_selection_change(change)
        self.merge_propositions_view.set_active_key(key, previous_key=active_key)
        self._update_proposition_actions()
        return change.after

    def _activate_merge_propositions(self, sender, keys):
        """Compare the stable ordered union; selection never accepts a suggestion."""
        keys = tuple(dict.fromkeys(keys))
        if not keys:
            if self.selection.state.is_merge_mode:
                self._cancel_merge_mode()
            self.merge_propositions_view.set_active_keys(())
            return self.selection.state
        if len(keys) == 1:
            return self._activate_merge_proposition(sender, keys[0])
        self._project_proposition_state()
        catalog = self.merge_propositions.catalog
        if any(
            catalog.entry_for(key) is None
            or catalog.status_for(key) is not PropositionStatus.PENDING
            for key in keys
        ):
            if self.selection.state.is_merge_mode:
                self._cancel_merge_mode()
            self._refresh_propositions()
            self.merge_propositions_view.select_keys(keys)
            logger.warning('Only pending suggestions with live units can be reviewed together.')
            return self.selection.state
        ordered = tuple(
            dict.fromkeys(
                unit for key in keys for unit in catalog.entry_for(key).proposition.unit_ids
            )
        )
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            change = self.selection.switch_merge_proposition(
                keys[0],
                ordered,
                proposition_ids=keys,
            )
        else:
            change = self.selection.enter_merge_proposition(
                keys[0],
                ordered,
                self._workflow_context(),
                proposition_ids=keys,
            )
        self._show_merge_view()
        self._set_merge_mode_ui(True)
        self._apply_selection_change(change)
        self.merge_propositions_view.set_active_keys(keys)
        self._update_proposition_actions()
        return change.after

    def _review_merge_proposition(self, sender, key):
        """Compatibility alias for explicit programmatic review requests."""
        return self._activate_merge_proposition(sender, key)

    def _navigate_merge_proposition(self, direction, callback=None, ordered_keys=None):
        if self._proposition_shortcut_blocked_by_text_input():
            if callback:
                callback(self.selection.state)
            return
        current = self._active_merge_proposition_key() or (
            self.merge_propositions_view.current_key
            if self.merge_propositions_view is not None
            else None
        )
        self._project_proposition_state()
        key = self._pending_proposition_relative_to(current, direction, ordered_keys)
        if key is not None:
            self._activate_merge_proposition(self.merge_propositions_view, key)
        else:
            if self.selection.state.is_merge_mode:
                self._cancel_merge_mode()
            self._refresh_propositions()
            if current is not None:
                self.merge_propositions_view.select_key(current)
        if callback:
            callback(self.selection.state)
        return self.selection.state

    def next_merge_proposition(self, callback=None):
        """Cancel the current workspace and review the next pending proposition."""
        return self._navigate_merge_proposition('next', callback=callback)

    def previous_merge_proposition(self, callback=None):
        """Cancel the current workspace and review the previous pending proposition."""
        return self._navigate_merge_proposition('previous', callback=callback)

    def _reject_merge_proposition(self, sender, key):
        before = self.selection.snapshot()
        workflow_before = self._merge_workflow_history_context()
        ordered_keys = self.merge_propositions_view.visible_keys()
        if self.selection.state.is_merge_mode:
            if self._active_merge_proposition_key() != key:
                logger.warning('Only the active merge proposition can be rejected.')
                return
        self._project_proposition_state()
        self.merge_propositions.reject(key)
        self._refresh_propositions()
        next_key = self._pending_proposition_relative_to(key, 'next', ordered_keys)
        if next_key is not None:
            self._activate_merge_proposition(self.merge_propositions_view, next_key)
        elif self.selection.state.is_merge_mode:
            self._cancel_merge_mode()
        self._global_history.action(
            self.merge_propositions,
            description=f'reject merge proposition {key}',
            selection_before=before,
            selection_after=self.selection.snapshot(),
            workflow_context=workflow_before,
            workflow_context_after=self._merge_workflow_history_context(),
        )
        if self.selection.state.is_merge_mode:
            self._set_merge_mode_ui(True)
        self._update_save_feedback()
        return self.selection.state

    def reject_merge_proposition(self, callback=None):
        """Reject the active proposition and review the next pending one."""
        if self._proposition_shortcut_blocked_by_text_input():
            if callback:
                callback(self.selection.state)
            return
        if len(self._active_merge_proposition_keys()) > 1:
            logger.warning('Select one suggestion to reject it individually.')
            if callback:
                callback(self.selection.state)
            return self.selection.state
        key = self._active_merge_proposition_key()
        if key is not None:
            self._reject_merge_proposition(self.merge_propositions_view, key)
        if callback:
            callback(self.selection.state)
        return self.selection.state

    def _reset_merge_proposition(self, sender, key):
        if self.selection.state.is_merge_mode:
            self._cancel_merge_mode()
        before = self.selection.snapshot()
        self._project_proposition_state()
        try:
            self.merge_propositions.reset(key)
        except ValueError as e:
            logger.warning('%s', e)
            self._refresh_propositions()
            self.merge_propositions_view.select_key(key)
            return
        self._refresh_propositions()
        self._activate_merge_proposition(self.merge_propositions_view, key)
        self._global_history.action(
            self.merge_propositions,
            description=f'reset merge proposition {key}',
            selection_before=before,
            selection_after=self.selection.snapshot(),
            workflow_context_after=self._merge_workflow_history_context(),
        )
        self._set_merge_mode_ui(True)
        self._update_save_feedback()
        return self.selection.state

    def reset_merge_proposition(self, callback=None):
        """Reset the highlighted review and reopen it when actionable."""
        if self._proposition_shortcut_blocked_by_text_input():
            if callback:
                callback(self.selection.state)
            return
        view = self.merge_propositions_view
        if self.merge_propositions_view and len(self.merge_propositions_view.selected_keys) > 1:
            logger.warning('Select one suggestion to reset its review.')
            if callback:
                callback(self.selection.state)
            return self.selection.state
        key = view.current_key if view is not None else None
        if key is not None and view.can_trigger('reset'):
            self._reset_merge_proposition(view, key)
        if callback:
            callback(self.selection.state)
        return self.selection.state

    def add_to_merge(self, cluster_ids, insertion=None, callback=None):
        """Transfer candidate IDs into the Merge workspace."""
        self._settle_selection(require_similarity=True)
        cluster_ids = tuple(cluster_ids)
        candidates = set(self.similarity_view.get_ids())
        if not set(cluster_ids) <= candidates:
            logger.warning('Merge candidates must be visible in Similarity View.')
            return
        change = self.selection.add_to_merge(cluster_ids, insertion=insertion)
        self._apply_selection_change(change, callback=callback)
        return change.after

    def transfer_to_primary(self, cluster_ids, callback=None):
        """Transfer visible IDs into Cluster selection or the active Merge workspace."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.transfer_to_primary(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def transfer_to_similarity(self, cluster_ids, callback=None):
        """Transfer IDs from the current primary role into Similarity."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.transfer_to_similarity(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def transfer_cluster(self, cluster_id, callback=None):
        """Transfer one effective cluster according to its current role."""
        self._settle_selection()
        state = self.selection.state
        if cluster_id in state.merge_ids:
            return self.transfer_to_similarity((cluster_id,), callback=callback)
        if cluster_id in state.similar_ids:
            return self.transfer_to_primary((cluster_id,), callback=callback)
        logger.warning('Cluster %s is not in the effective selection.', cluster_id)

    def remove_from_merge(self, cluster_ids, callback=None):
        """Transfer staged candidates back to Similarity View."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.remove_from_merge(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def deselect_from_merge(self, cluster_ids, callback=None):
        """Remove staged clusters entirely from the active Merge selection."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.deselect_from_merge(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def reorder_merge(self, cluster_ids, insertion, callback=None):
        """Reorder staged candidates and their scientific presentation order."""
        self._settle_selection()
        change = self.selection.reorder_merge(cluster_ids, insertion)
        self._apply_selection_change(change, callback=callback, refresh_similarity=False)
        return change.after

    def select_first_similar(self, n=None, callback=None):
        """Select N eligible similar clusters, advancing after the current selection."""
        self._select_similar_batch(n=n, callback=callback)

    def select_previous_similar(self, callback=None):
        """Select the preceding batch of eligible similar clusters in visible order."""
        self._select_similar_batch(backwards=True, callback=callback)

    def _select_similar_batch(self, n=None, *, backwards=False, callback=None):
        self._settle_selection()
        select_from_start = n is not None
        if n is not None:
            self.n_similar_clusters_to_select = self._validate_n_similar_clusters_to_select(n)
        n = self.n_similar_clusters_to_select
        if self._similarity_pending:
            self.similarity_view._schedule_callback(callback, None)
            return

        # Native tables expose current IDs synchronously. Create the mutation in
        # this turn: a deferred candidate-list callback can otherwise outlive its
        # reference, model, workflow, or widgets. Only completion stays asynchronous.
        cluster_ids = self.similarity_view.get_navigable_ids()
        selected = self.similarity_view.get_selected_ids()
        if backwards:
            selected = set(selected)
            end = next(
                (index for index, cluster_id in enumerate(cluster_ids) if cluster_id in selected),
                len(cluster_ids),
            )
            self.similarity_view.select(cluster_ids[max(0, end - n) : end], callback=callback)
            return
        start = 0
        if not select_from_start:
            if selected and selected[-1] in cluster_ids:
                start = cluster_ids.index(selected[-1]) + 1
        self.similarity_view.select(cluster_ids[start : start + n], callback=callback)

    def set_skip_masked_clusters(self, skip_masked, callback=None):
        """Set whether navigation in the cluster view skips noise and MUA clusters."""
        self.skip_masked_clusters = self._validate_skip_masked_clusters(skip_masked)
        self._apply_skip_masked('cluster_view', 'skip_noise_and_mua', self.skip_masked_clusters)
        if callback:
            callback(self.skip_masked_clusters)

    def set_skip_masked_similar(self, skip_masked, callback=None):
        """Set whether navigation and N-similar selection in the similarity view skip
        noise and MUA clusters."""
        self.skip_masked_similar = self._validate_skip_masked_clusters(skip_masked)
        self._apply_skip_masked(
            'similarity_view', 'skip_noise_and_mua_in_similar', self.skip_masked_similar
        )
        if callback:
            callback(self.skip_masked_similar)

    def _apply_skip_masked(self, view_name, action_name, value):
        view = getattr(self, view_name, None)
        if view is not None:
            view.skip_masked = value
        select_actions = getattr(self, 'select_actions', None)
        if select_actions:
            action = select_actions.get(action_name)
            if action is not None:
                action.setChecked(value)

    def first(self, callback=None):
        """Select the first cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('first'):
            return
        self.cluster_view.first()

    def last(self, callback=None):
        """Select the last cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('last'):
            return
        self.cluster_view.last()

    # Other actions
    # -------------------------------------------------------------------------

    def is_dirty(self):
        """Return whether there are any pending changes."""
        data_dirty = (
            self._is_dirty
            if self._is_dirty in (False, True)
            else self._global_history.current_position > 0
        )
        review_dirty = bool(
            self.merge_propositions is not None and self.merge_propositions.is_dirty()
        )
        return data_dirty or review_dirty

    def _update_save_feedback(self, saved=False):
        """Reflect the current curation-save state in the attached GUI."""
        if self.gui is None:
            return
        is_dirty = not saved and self.is_dirty()
        self.gui._set_dirty(is_dirty)
        save_action = self.gui.file_actions.get('save')
        if save_action is not None:
            save_action.setEnabled(is_dirty)
        if saved:
            self.gui.status_message = 'Curation changes saved.'

    def _can_undo_parent_restore(self):
        return (
            self._global_history.current_position > 0
            and self._global_history.current_item.description == 'restore_parents'
        )

    def undo(self):
        """Undo the last action."""
        self._settle_selection()
        if (
            self.selection.state.is_merge_mode
            and self._active_merge_proposition_key() is None
            and not self._can_undo_parent_restore()
        ):
            logger.warning('Undo is unavailable while a Merge workspace is active.')
            return
        # Selection-only exploration does not create history entries. Preserve the exact
        # state at the time undo is requested so redo remains a true inverse operation.
        if self._global_history.current_position > 0:
            workflow_after = self._merge_workflow_history_context()
            current_context = self._global_history.current_item.workflow_context_after
            if (
                workflow_after is None
                and isinstance(current_context, dict)
                and current_context.get('mode') == 'post_merge'
            ):
                workflow_after = {
                    'mode': 'post_merge',
                    'tables': self._workflow_context(),
                }
            self._global_history.update_current_context(
                selection_after=self.selection.snapshot(),
                workflow_context_after=workflow_after,
            )
        self._global_history.undo()

    def redo(self):
        """Undo the last undone action."""
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            index = self._global_history.current_position + 1
            history = self._global_history._history
            if index >= len(history) or not self._is_merge_history_context(
                history[index].workflow_context
            ):
                logger.warning('Redo is unavailable for this Merge workspace.')
                return
        self._global_history.redo()

    def save(self):
        """Save the manual clustering back to disk.

        This method emits the `save_clustering(spike_clusters, groups, *labels)` event.
        After every save step succeeds, it emits `curation_saved`.
        It is up to the caller to react to this event and save the data to disk.

        """
        self._settle_selection()
        spike_clusters = self.clustering.spike_clusters
        groups = {
            c: self.cluster_meta.get('group', c) or 'unsorted' for c in self.clustering.cluster_ids
        }
        # List of tuples (field_name, dictionary).
        labels = [
            (field, self.get_labels(field))
            for field in self.cluster_meta.fields
            if field not in ('next_cluster')
        ]
        emit('save_clustering', self, spike_clusters, groups, *labels)
        if self.merge_propositions is not None:
            emit(
                'save_proposition_reviews',
                self,
                self.merge_propositions.catalog.review_mapping(),
            )
            self.merge_propositions.mark_saved()
        # Cache the spikes_per_cluster array.
        self._save_spikes_per_cluster()
        self._is_dirty = False
        self._update_save_feedback(saved=True)
        emit('curation_saved', self)

    def block(self):
        """Block until there are no pending actions.

        Only used in the automated testing suite.

        """
        debouncers = (
            self.cluster_view.debouncer,
            self.similarity_view.debouncer,
        )
        for _ in range(100):
            for debouncer in debouncers:
                debouncer.flush()
            _block(
                lambda: (
                    self.task_logger.has_finished()
                    and not self._is_busy
                    and not self._similarity_pending
                )
            )
            if not any(debouncer.has_pending for debouncer in debouncers):
                break
        else:  # pragma: no cover
            raise RuntimeError('Could not flush pending selections.')
        assert not self._is_busy
        _wait(50)
