"""Edit > Precompute full correlograms: a blocking, cancellable progress dialog."""

import logging
from concurrent.futures import CancelledError
from threading import Event, Thread

from PyQt5.QtWidgets import QProgressBar

from phy.gui.qt import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    Qt,
    QTimer,
    QVBoxLayout,
)

from .correlogram_precompute import (
    PrecomputeStatus,
    created_units,
    plan_precompute,
    run_precompute,
)

logger = logging.getLogger(__name__)

TITLE = 'Precompute full correlograms'


def format_time_left(seconds):
    if seconds is None:
        return 'estimating time left'
    if seconds < 60:
        return 'less than a minute left'
    if seconds < 3600:
        return f'about {round(seconds / 60)} min left'
    return f'about {seconds / 3600:.1f} h left'


class PrecomputeDialog(QDialog):
    """Application-modal progress: units done, time left and Cancel.

    Closing or Escape request cancellation; the dialog stays until the workers
    have stopped, so no curation can change memberships while they run.
    """

    def __init__(self, status, cancel, parent=None, poll_ms=100):
        super().__init__(parent)
        self.status, self.cancel_event = status, cancel
        self._finished = False
        self.setWindowTitle(TITLE)
        self.setWindowModality(Qt.ApplicationModal)
        layout = QVBoxLayout(self)
        self.label = QLabel(self)
        self.label.setMinimumWidth(420)
        layout.addWidget(self.label)
        self.bar = QProgressBar(self)
        self.bar.setRange(0, 1000)
        layout.addWidget(self.bar)
        row = QHBoxLayout()
        row.addStretch(1)
        self.cancel_button = QPushButton('Cancel', self)
        self.cancel_button.clicked.connect(self.cancel)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        self._timer = QTimer(self)
        self._timer.setInterval(poll_ms)
        self._timer.timeout.connect(self._poll)
        self._thread = None
        self.outcome = {}
        self.refresh()

    def cancel(self):
        self.cancel_event.set()
        self.cancel_button.setEnabled(False)
        self.refresh()

    def reject(self):
        if self._finished:
            super().reject()
        else:
            self.cancel()

    def closeEvent(self, event):
        if self._finished:
            super().closeEvent(event)
        else:
            self.cancel()
            event.ignore()

    def refresh(self, stage=None):
        s = self.status.snapshot()
        lines = [
            f'Full-recording correlograms of {s["units_total"]:,} unit(s) created by curation.'
        ]
        if self.cancel_event.is_set():
            lines.append('Cancelling… computed correlograms are kept.')
        elif stage is not None:
            lines.append(stage)
        elif s['stage'].startswith('Counting in') or s['stage'] == 'Saving correlograms':
            lines.append(f'{s["stage"]} · {s["fraction"]:.0%} · {format_time_left(s["eta"])}')
        elif s['stage'] == 'Computing':
            lines.append(
                f'{s["units_done"]:,} / {s["units_total"]:,} units done · '
                f'{format_time_left(s["eta"])}'
            )
        else:
            lines.append(f'{s["stage"]}…')
        self.label.setText('\n'.join(lines))
        self.bar.setValue(int(1000 * s['fraction']))

    def planning(self, done, total):
        self.refresh(f'Finding correlogram partners: {done:,} / {total:,} units')
        QApplication.processEvents()

    def run(self, work):
        """Run ``work()`` on a worker thread while this modal dialog is shown."""

        def target():
            try:
                self.outcome['result'] = work()
            except BaseException as error:  # Re-raised on the GUI thread.
                self.outcome['error'] = error

        self._thread = Thread(target=target, name='phy-ccg-precompute', daemon=True)
        self._thread.start()
        self._timer.start()
        if self._thread.is_alive():
            self.exec_()
        self._timer.stop()
        self._thread.join()
        self._finish()
        if 'error' in self.outcome:
            raise self.outcome['error']
        return self.outcome.get('result')

    def _poll(self):
        self.refresh()
        if self._thread is not None and not self._thread.is_alive():
            self._finish()

    def _finish(self):
        if not self._finished:
            self._finished = True
            self._timer.stop()
            if self.isVisible():
                self.done(0)


def _grid(controller, view):
    if view is not None:
        return float(view.bin_size), float(view.window_size)
    from .correlogram_store import read_prepared_grid

    try:
        hint = read_prepared_grid(controller.dir_path, hint_only=True)
    except (OSError, ValueError, KeyError, TypeError):
        hint = None
    if hint:
        return float(hint['bin_size']), float(hint['window_size'])
    return 0.0002, 0.1


def _message(gui, text):
    logger.info(text)
    if gui is not None:
        gui.status_message = text


def precompute_full_correlograms(controller, gui=None, *, dialog_factory=PrecomputeDialog):
    """Compute and keep full correlograms of this round's curated units at once.

    Uses the correlogram view's grid and its service's persistent cache (so the
    results appear immediately when selected), and the automatic worker,
    memory and temporary disk budgets of ``phy build-correlogram-summaries``.
    """
    from .automatic_preparation import for_package
    from .correlogram_session_cache import PersistentEvidenceCache

    session = controller.bounded_session
    anchors = created_units(session)
    if not anchors:
        _message(gui, 'No units created by curation in this round: nothing to precompute.')
        return None
    view = gui.get_view('SampledCorrelogramView') if gui is not None else None
    service = getattr(view, 'full_service', None)
    bin_size, window_size = _grid(controller, view)
    cache = getattr(service, 'persistent_cache', None)
    owned = cache is None
    if owned:
        cache = PersistentEvidenceCache(controller.dir_path)
    supervisor = getattr(controller, 'supervisor', None)
    propositions = getattr(supervisor, 'merge_propositions', None)
    catalog = propositions.catalog if propositions is not None else None
    similarity = controller.similarity_functions[controller.similarity]
    settings = for_package(controller.dir_path)
    source_dir = getattr(getattr(controller, '_live_summaries', None), '_source_path', None)
    status = PrecomputeStatus(units_total=len(anchors))
    cancel = Event()
    dialog = dialog_factory(status, cancel, parent=gui)
    try:
        dialog.show()
        plan = plan_precompute(
            session,
            lambda unit: (other for other, _ in similarity(unit)),
            catalog,
            anchors=anchors,
            cancel=cancel.is_set,
            progress=dialog.planning,
        )
        result = dialog.run(
            lambda: run_precompute(
                controller.dir_path,
                plan,
                cache,
                bin_size=bin_size,
                window_size=window_size,
                source_dir=source_dir,
                policy={
                    'exclude_auto': getattr(view, 'exclude_auto', False),
                    'exclude_cross': getattr(view, 'exclude_cross', False),
                    'exclusion_ms': getattr(view, 'exclusion_ms', 0.3),
                },
                workers=settings['workers'],
                memory_bytes=settings['memory_bytes'],
                temp_bytes=settings['temp_bytes'],
                cancel=cancel.is_set,
                status=status,
            )
        )
    except CancelledError:
        s = status.snapshot()
        _message(
            gui,
            f'Correlogram precompute cancelled: {s["units_ready"]:,} / {s["units_total"]:,} '
            'units fully available.',
        )
        return None
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        _message(gui, f'Correlogram precompute failed: {error}')
        return None
    finally:
        dialog._finish()
        dialog.deleteLater()
        if owned:
            cache.close()
    text = (
        f'Full correlograms ready for {result["units_ready"]:,} / {result["units_total"]:,} curated unit(s): '
        f'{result["pairs_computed"]:,} computed, {result["pairs_reused"]:,} already available.'
    )
    if result['unavailable']:
        reason = next(iter(result['unavailable'].values()))
        text += f' {len(result["unavailable"]):,} unavailable ({reason}).'
    _message(gui, text)
    return result
