"""CLI tool."""


# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import sys
from concurrent.futures import CancelledError
from contextlib import contextmanager
from pathlib import Path
from traceback import format_exception

import click
from phylib import _Formatter, _logger_date_fmt, _logger_fmt, add_default_handler  # noqa  # noqa

from phy import __version_git__
from phy.gui.qt import QtDialogLogger
from phy.utils.profiling import _enable_pdb, _enable_profiler

from ._config import _config_execution_kwargs
from .base import BaseController, FeatureMixin, TemplateMixin, TraceMixin, WaveformMixin  # noqa
from .large_recording.refractory_resources import (
    DEFAULT_RP_MAX_BYTES,
    DEFAULT_RP_MEMORY_BYTES,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# CLI utils
# ------------------------------------------------------------------------------

DEBUG = False
if '--debug' in sys.argv:  # pragma: no cover
    DEBUG = True
    sys.argv.remove('--debug')


if '--pdb' in sys.argv:  # pragma: no cover
    sys.argv.remove('--pdb')
    _enable_pdb()


# Add `profile` in the builtins.
if '--lprof' in sys.argv or '--prof' in sys.argv:  # pragma: no cover
    _enable_profiler('--lprof' in sys.argv)
    if '--prof' in sys.argv:
        sys.argv.remove('--prof')
    if '--lprof' in sys.argv:
        sys.argv.remove('--lprof')


# ------------------------------------------------------------------------------
# Set up logging with the CLI tool
# ------------------------------------------------------------------------------


def exceptionHandler(exception_type, exception, traceback):  # pragma: no cover
    tb = ''.join(format_exception(exception_type, exception, traceback))
    logger.error('An error has occurred (%s): %s\n%s', exception_type.__name__, exception, tb)


@contextmanager
def capture_exceptions():  # pragma: no cover
    """Log exceptions instead of crashing the GUI, and display an error dialog on errors."""
    logger.debug('Start capturing exceptions.')

    # Add a custom exception hook.
    excepthook = sys.excepthook
    sys.excepthook = exceptionHandler

    # Add a dialog exception handler.
    handler = QtDialogLogger()
    handler.setLevel(logging.ERROR)
    logging.getLogger('phy').addHandler(handler)

    yield

    # Reset the original exception hook.
    sys.excepthook = excepthook

    # Remove the dialog exception handler.
    logging.getLogger('phy').removeHandler(handler)

    logger.debug('Stop capturing exceptions.')


# ------------------------------------------------------------------------------
# Root CLI tool
# ------------------------------------------------------------------------------


@click.group()
@click.version_option(version=__version_git__)
@click.help_option('-h', '--help')
@click.pass_context
def phycli(ctx):
    """Interactive visualization and manual spike sorting of large-scale ephys data."""
    add_default_handler(level='DEBUG' if DEBUG else 'INFO', logger=logging.getLogger('phy'))
    add_default_handler(level='DEBUG' if DEBUG else 'INFO', logger=logging.getLogger('phylib'))
    add_default_handler(level='DEBUG' if DEBUG else 'INFO', logger=logging.getLogger('mtscomp'))


# ------------------------------------------------------------------------------
# GUI command wrapper
# ------------------------------------------------------------------------------


def _python_execution_option(f):
    return click.option(
        '--allow-python-execution',
        is_flag=True,
        default=False,
        help='Execute trusted legacy params.py files as Python. May run arbitrary code.',
    )(f)


def _gui_command(f):
    """Command options for GUI commands."""
    f = click.option(
        '--clear-cache/--no-clear-cache',
        default=False,
        help='Clear the .phy cache in the data directory.',
    )(f)
    f = click.option(
        '--clear-state/--no-clear-state',
        default=False,
        help='Clear the GUI state in `~/.phy/` and in `.phy`.',
    )(f)
    return f


# ------------------------------------------------------------------------------
# Raw data GUI
# ------------------------------------------------------------------------------


@phycli.command('trace-gui')  # pragma: no cover
@click.argument('dat-path', type=click.Path(exists=True))
@click.option('-s', '--sample-rate', type=float)
@click.option('-d', '--dtype', type=str)
@click.option('-n', '--n-channels', type=int)
@click.option('-h', '--offset', type=int)
@click.option('-f', '--fortran', type=bool, is_flag=True)
@_gui_command
@_python_execution_option
@click.pass_context
def cli_trace_gui(ctx, dat_path, **kwargs):
    """Launch the trace GUI on a raw data file."""
    from .trace.gui import trace_gui

    with capture_exceptions():
        kwargs['n_channels_dat'] = kwargs.pop('n_channels')
        kwargs['order'] = 'F' if kwargs.pop('fortran', None) else None
        trace_gui(dat_path, **kwargs)


# ------------------------------------------------------------------------------
# Template GUI
# ------------------------------------------------------------------------------


@phycli.command('template-gui')  # pragma: no cover
@click.argument('params-path', type=click.Path(exists=True))
@_gui_command
@_python_execution_option
@click.pass_context
def cli_template_gui(ctx, params_path, **kwargs):
    """Launch the template GUI on a params.py file."""
    from .template.gui import template_gui

    prof = __builtins__.get('profile', None)
    with capture_exceptions():
        if prof:
            from phy.utils.profiling import _profile

            return _profile(prof, 'template_gui(params_path, **kwargs)', globals(), locals())
        template_gui(params_path, **kwargs)


@phycli.command('template-describe')
@click.argument('params-path', type=click.Path(exists=True))
@_python_execution_option
@click.pass_context
def cli_template_describe(ctx, params_path, allow_python_execution=False):
    """Describe a template file."""
    from .template.gui import template_describe

    template_describe(params_path, allow_python_execution=allow_python_execution)


# ------------------------------------------------------------------------------
# Long-recording batch commands
# ------------------------------------------------------------------------------


@phycli.command('prepare-large')
@click.argument('params-path', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument('output-dir', type=click.Path(path_type=Path))
@click.option('--duration', 'duration_seconds', type=click.FloatRange(min=0, min_open=True))
@click.option('--valid-intervals', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--max-spikes', type=click.IntRange(min=1), default=2000000, show_default=True)
@click.option('--max-bytes', type=click.IntRange(min=1), default=536870912, show_default=True)
@click.option('--window-seconds', type=click.FloatRange(min=0, min_open=True), default=30.0)
@click.option('--stratum-seconds', type=click.FloatRange(min=0, min_open=True), default=3600.0)
@click.option('--seed', type=click.IntRange(min=0), default=0)
@click.option('--bin-seconds', type=click.FloatRange(min=0, min_open=True), default=3600.0)
@click.option('--batch-size', type=click.IntRange(min=1), default=100000)
@click.option(
    '--workers', type=click.IntRange(min=1, max=32), help='Automatic by default, up to 4 workers.'
)
@click.option(
    '--window-policy',
    type=click.Choice(['auto', 'producer', 'generated']),
    default='auto',
    show_default=True,
    help='Prefer producer waveform windows, require them, or generate new windows.',
)
@click.option(
    '--summary-store',
    type=click.Path(path_type=Path),
    help='Build a separate unit-contiguous acceleration store at this new path.',
)
@click.option('--rp-summaries', is_flag=True, help='Prepare exact original-unit RP summaries.')
@click.option('--rp-summary-max-bytes', type=click.IntRange(min=1), default=DEFAULT_RP_MAX_BYTES)
@click.option(
    '--rp-summary-memory-bytes',
    type=click.IntRange(min=1),
    default=None,
    show_default=True,
    help='Memory budget for exact RP summary construction.',
)
@click.option('--store-timestamps', is_flag=True, help='Include exact ticks in --summary-store.')
@click.option('--summary-store-max-bytes', type=click.IntRange(min=1), default=68719476736)
@click.option(
    '--correlogram-summaries',
    is_flag=True,
    help='Prepare exact full-recording ACGs and candidate CCGs.',
)
@click.option('--correlogram-max-bytes', type=click.IntRange(min=1), default=2147483648)
@click.option(
    '--correlogram-memory-bytes',
    type=click.IntRange(min=1),
    help='Automatic memory budget unless specified.',
)
@click.option('--correlogram-max-pairs', type=click.IntRange(min=1), default=100000)
@click.option('--correlogram-neighbors', type=click.IntRange(min=0, max=100), default=50)
@click.option(
    '--inherit-parent-history/--no-inherit-parent-history',
    default=True,
    help='Carry verified previous-round parent partitions when available.',
)
@click.option(
    '--preparation-temp-bytes',
    type=click.IntRange(min=1),
    default=None,
    help='Automatic temporary disk budget for optional RP/correlogram preparation.',
)
@click.option('--selected-parent-history-max-bytes', type=click.IntRange(min=1), default=67108864)
def cli_prepare_large(params_path, output_dir, valid_intervals=None, **kwargs):
    """Prepare bounded shared-window evidence and complete-sorting summaries.

    VALID_INTERVALS is an optional int64 .npy array of acquisition [start, end) tick pairs.
    Duration/exposure must be authoritative; it is never inferred from spike silence.
    """
    import json

    import numpy as np

    from .large_recording.prepare import prepare_large
    from .large_recording.progress import ProgressReporter

    try:
        from .large_recording.automatic_preparation import announce, for_prepare

        for_prepare(params_path, output_dir, kwargs)
        announce(
            {
                'workers': kwargs['workers'],
                'memory_bytes': kwargs['correlogram_memory_bytes'],
                'temp_bytes': kwargs['preparation_temp_bytes'],
            }
        )
        intervals = np.load(valid_intervals, allow_pickle=False) if valid_intervals else None
        with ProgressReporter() as progress:
            output = prepare_large(
                params_path,
                output_dir,
                valid_intervals=intervals,
                cancel=progress.check_cancelled,
                progress=progress,
                **kwargs,
            )
    except CancelledError as error:
        raise click.ClickException('Operation cancelled.') from error
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f'Prepared bounded evidence: {output}')
    from .large_recording.history_memory import read_manifest

    manifest = read_manifest(output / '_phy_curation_manifest.json')
    coverage = manifest['waveform_coverage']
    click.echo(
        f'Stored waveforms: {coverage["retained_rows"]:,} retained / '
        f'{coverage["source_rows"]:,} source; {coverage["dropped_rows"]:,} omitted.'
    )


@phycli.command('build-rp-summaries')
@click.argument('bounded-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--source-dir', type=click.Path(exists=True, path_type=Path))
@click.option('--max-bytes', type=click.IntRange(min=1), default=DEFAULT_RP_MAX_BYTES)
@click.option(
    '--memory-bytes', type=click.IntRange(min=1), help='Automatic memory budget unless specified.'
)
@click.option('--batch-size', type=click.IntRange(min=1), default=100000)
@click.option(
    '--workers', type=click.IntRange(min=1, max=32), help='Automatic by default, up to 4 workers.'
)
@click.option(
    '--temp-bytes',
    type=click.IntRange(min=1),
    default=None,
    help='Automatic total temporary preparation disk budget, separate from the artifact budget.',
)
def cli_build_rp_summaries(bounded_dir, **kwargs):
    """Prepare optional exact RP counts for the original units of a bounded package."""
    from .large_recording.progress import ProgressReporter
    from .large_recording.refractory_store import build_refractory_summaries

    try:
        from .large_recording.automatic_preparation import announce, for_package

        settings = for_package(
            bounded_dir, **{key: kwargs[key] for key in ('workers', 'memory_bytes', 'temp_bytes')}
        )
        kwargs.update(settings)
        announce(settings)
        with ProgressReporter() as progress:
            output = build_refractory_summaries(
                bounded_dir, cancel=progress.check_cancelled, progress=progress, **kwargs
            )
    except CancelledError as error:
        raise click.ClickException('Operation cancelled.') from error
    except (ValueError, OSError, OverflowError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f'Prepared RP summaries: {output}')


@phycli.command('build-correlogram-summaries')
@click.argument('bounded-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--source-dir', type=click.Path(exists=True, path_type=Path))
@click.option('--max-bytes', type=click.IntRange(min=1), default=2147483648)
@click.option(
    '--memory-bytes', type=click.IntRange(min=1), help='Automatic memory budget unless specified.'
)
@click.option(
    '--bin-size',
    type=click.FloatRange(min=0, min_open=True),
    default=0.0002,
    help='Bin width in seconds (default: 0.0002).',
)
@click.option(
    '--window-size',
    type=click.FloatRange(min=0, min_open=True),
    default=0.1,
    help='Full window width in seconds (default: 0.1).',
)
@click.option('--max-pairs', type=click.IntRange(min=1), default=100000)
@click.option('--neighbors', type=click.IntRange(min=0, max=100), default=50)
@click.option('--batch-size', type=click.IntRange(min=1), default=100000)
@click.option(
    '--workers', type=click.IntRange(min=1, max=32), help='Automatic by default, up to 4 workers.'
)
@click.option(
    '--temp-bytes',
    type=click.IntRange(min=1),
    default=None,
    help='Automatic total temporary preparation disk budget, separate from the artifact budget.',
)
def cli_build_correlogram_summaries(bounded_dir, **kwargs):
    """Prepare optional full-recording ACGs and candidate-pair CCGs."""
    from .large_recording.correlogram_store import build_correlogram_store
    from .large_recording.progress import ProgressReporter

    try:
        from .large_recording.automatic_preparation import announce, for_package

        settings = for_package(
            bounded_dir, **{key: kwargs[key] for key in ('workers', 'memory_bytes', 'temp_bytes')}
        )
        kwargs.update(settings)
        announce(settings)
        with ProgressReporter() as progress:
            output = build_correlogram_store(
                bounded_dir, cancel=progress.check_cancelled, progress=progress, **kwargs
            )
    except CancelledError as error:
        raise click.ClickException('Operation cancelled.') from error
    except (ValueError, OSError, OverflowError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f'Prepared correlogram summaries: {output}')


@phycli.command('build-summary-store')
@click.argument('bounded-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output-dir', type=click.Path(path_type=Path))
@click.option('--source-dir', type=click.Path(exists=True, path_type=Path))
@click.option('--max-bytes', type=click.IntRange(min=1), default=68719476736)
@click.option('--batch-size', type=click.IntRange(min=1), default=1000000)
@click.option('--workers', type=click.IntRange(min=1, max=32), default=1, show_default=True)
@click.option('--timestamps', is_flag=True, help='Include exact ticks for curated RP queries.')
@click.option(
    '--amplitude-index/--rows-only',
    default=True,
    show_default=True,
    help='Also prepare fast amplitude-threshold summaries.',
)
def cli_build_summary_store(bounded_dir, output_dir, **kwargs):
    """Accelerate an existing bounded package without changing its saved curation."""
    from .large_recording.progress import ProgressReporter
    from .large_recording.summary_store import build_summary_store

    accelerate = kwargs.pop('amplitude_index')
    workers = kwargs.pop('workers')
    output = None
    try:
        with ProgressReporter() as progress:
            if accelerate:
                from .large_recording.range_build import preflight_summary_store

                preflight_summary_store(
                    bounded_dir, kwargs['max_bytes'], timestamps=kwargs['timestamps']
                )
            output, reference = build_summary_store(
                bounded_dir,
                output_dir,
                progress=progress,
                cancel=progress.check_cancelled,
                workers=workers,
                return_reference=True,
                **kwargs,
            )
            if accelerate:
                _build_amplitude_index(
                    bounded_dir,
                    output / 'amplitude-index',
                    kwargs['max_bytes'],
                    progress,
                    reference,
                    workers=workers,
                    cancel=progress.check_cancelled,
                )
    except CancelledError as error:
        raise click.ClickException('Operation cancelled.') from error
    except (ValueError, OSError) as error:
        message = str(error)
        if output is not None:
            message = (
                f'Row snapshot ready at {output}; amplitude-index preparation failed: '
                f'{error}. Retry with build-amplitude-index.'
            )
        raise click.ClickException(message) from error
    click.echo(f'Prepared summary snapshot: {output}')


@phycli.command('attach-summary-store')
@click.argument('bounded-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('store-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
def cli_attach_summary_store(bounded_dir, store_dir):
    """Attach an existing compatible summary snapshot without rebuilding."""
    from .large_recording.summary_store import attach_summary_store

    try:
        _, reference = attach_summary_store(bounded_dir, store_dir, return_reference=True)
        candidate = store_dir / 'amplitude-index'
        if candidate.is_dir():
            from .large_recording.range_index import attach_amplitude_index

            attach_amplitude_index(bounded_dir, candidate, expected_reference=reference)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f'Attached summary snapshot: {store_dir}')


def _build_amplitude_index(
    bounded_dir, output_dir, max_bytes, progress, reference=None, workers=1, cancel=None
):
    from .large_recording.range_build import build_amplitude_index
    from .large_recording.range_intervals import RangeUnavailableError

    try:
        options = {'expected_reference': reference} if reference is not None else {}
        return build_amplitude_index(
            bounded_dir,
            output_dir,
            max_bytes=max_bytes,
            progress=progress,
            workers=workers,
            cancel=cancel,
            **options,
        )
    except RangeUnavailableError as error:
        click.echo(f'Using the verified row store: {error}', err=True)


@phycli.command('build-amplitude-index')
@click.argument('bounded-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output-dir', type=click.Path(path_type=Path))
@click.option('--max-bytes', type=click.IntRange(min=1), default=68719476736)
@click.option('--workers', type=click.IntRange(min=1, max=32), default=1, show_default=True)
def cli_build_amplitude_index(bounded_dir, output_dir, max_bytes, workers):
    """Add fast amplitude queries to an existing attached summary store."""
    from .large_recording.progress import ProgressReporter

    try:
        with ProgressReporter() as progress:
            path = _build_amplitude_index(
                bounded_dir,
                output_dir,
                max_bytes,
                progress,
                workers=workers,
                cancel=progress.check_cancelled,
            )
    except CancelledError as error:
        raise click.ClickException('Operation cancelled.') from error
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise click.ClickException(str(error)) from error
    if path:
        click.echo(f'Prepared amplitude index: {path}')


@phycli.command('attach-amplitude-index')
@click.argument('bounded-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('index-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
def cli_attach_amplitude_index(bounded_dir, index_dir):
    """Attach a compatible amplitude index to its original row store."""
    from .large_recording.range_index import attach_amplitude_index

    try:
        attach_amplitude_index(bounded_dir, index_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f'Attached amplitude index: {index_dir}')


@phycli.command('migrate-parent-history')
@click.argument('output-dir', type=click.Path(path_type=Path))
@click.option(
    '--ancestor',
    'ancestor_params',
    multiple=True,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help='Full-sorting params.py in oldest-to-newest order; include the current sorting.',
)
@click.option('--batch-size', type=click.IntRange(min=1), default=65536)
@click.option('--parent-history-max-bytes', type=click.IntRange(min=1), default=17179869184)
@click.option('--memory-bytes', type=click.IntRange(min=1), default=67108864)
def cli_migrate_parent_history(
    output_dir, ancestor_params, batch_size, parent_history_max_bytes, memory_bytes
):
    """Backfill exact available ancestry into a NEW self-contained full sorting.

    Original ancestors are read only. The history budget is separate from the
    additional disk needed for the complete output sorting.
    """
    from .large_recording.history_migration import migrate_parent_history
    from .large_recording.progress import ProgressReporter

    try:
        with ProgressReporter() as progress:
            output = migrate_parent_history(
                ancestor_params,
                output_dir,
                batch_size=batch_size,
                max_bytes=parent_history_max_bytes,
                memory_bytes=memory_bytes,
                cancel=progress.check_cancelled,
            )
    except CancelledError as error:
        raise click.ClickException('Operation cancelled.') from error
    except (ValueError, OSError, OverflowError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f'Published cumulative parent history: {output}')


@phycli.command('apply-curation')
@click.argument('source-params', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument('bounded-dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output-dir', type=click.Path(path_type=Path))
@click.option('--batch-size', type=click.IntRange(min=1), default=100000)
@click.option('--workers', type=click.IntRange(min=1, max=32), default=1, show_default=True)
@click.option(
    '--keep-parent-history',
    is_flag=True,
    help='Retain exact parent partitions for restoration in the next round.',
)
@click.option('--parent-history-max-bytes', type=click.IntRange(min=1), default=17179869184)
@click.option('--parent-history-max-atoms', type=click.IntRange(min=1, max=65535), default=65535)
@click.option(
    '--parent-history-memory-bytes',
    type=click.IntRange(min=1),
    default=None,
    help='Parent-history working memory budget in bytes. Default: PHY_HISTORY_MEMORY_BYTES, '
    'else one eighth of available memory, at most 8 GiB and at least 64 MiB.',
)
def cli_apply_curation(
    source_params,
    bounded_dir,
    output_dir,
    batch_size,
    workers,
    keep_parent_history,
    parent_history_max_bytes,
    parent_history_max_atoms,
    parent_history_memory_bytes,
):
    """Replay committed bounded curation into a new complete sorting."""
    from .large_recording.progress import ProgressReporter
    from .large_recording.replay import apply_curation

    try:
        with ProgressReporter() as progress:
            history = (
                {
                    'keep_parent_history': True,
                    'parent_history_max_bytes': parent_history_max_bytes,
                    'parent_history_max_atoms': parent_history_max_atoms,
                    'parent_history_memory_bytes': parent_history_memory_bytes,
                }
                if keep_parent_history
                else {}
            )
            output = apply_curation(
                source_params,
                bounded_dir,
                output_dir,
                batch_size=batch_size,
                workers=workers,
                cancel=progress.check_cancelled,
                progress=progress,
                **history,
            )
    except CancelledError as error:
        raise click.ClickException('Operation cancelled.') from error
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f'Published complete curated sorting: {output}')


# ------------------------------------------------------------------------------
# Kwik GUI
# ------------------------------------------------------------------------------


# Create the `phy cluster-manual file.kwik` command.
@phycli.command('kwik-gui')  # pragma: no cover
@click.argument('path', type=click.Path(exists=True))
@click.option('--channel-group', type=int)
@click.option('--clustering', type=str)
@_gui_command
@click.pass_context
def cli_kwik_gui(ctx, path, channel_group=None, clustering=None, **kwargs):
    """Launch the Kwik GUI on a Kwik file."""
    from .kwik.gui import kwik_gui

    with capture_exceptions():
        assert path
        kwik_gui(path, channel_group=channel_group, clustering=clustering, **kwargs)


@phycli.command('kwik-describe')
@click.argument('path', type=click.Path(exists=True))
@click.option('--channel-group', type=int, help='channel group')
@click.option('--clustering', type=str, help='clustering')
@click.pass_context
def cli_kwik_describe(ctx, path, channel_group=0, clustering='main'):
    """Describe a Kwik file."""
    from .kwik.gui import kwik_describe

    assert path
    kwik_describe(path, channel_group=channel_group, clustering=clustering)


# ------------------------------------------------------------------------------
# Conversion
# ------------------------------------------------------------------------------


@phycli.command('alf-convert')
@click.argument('subdirs', nargs=-1, type=click.Path(exists=True, file_okay=False, dir_okay=True))
@click.argument('out_dir', type=click.Path())
@_python_execution_option
@click.pass_context
def cli_alf_convert(ctx, subdirs, out_dir, allow_python_execution=False):
    """Convert an ephys dataset into ALF. If several directories are specified, it is assumed
    that each directory contains the data for one probe of the same recording."""
    from phylib.io.alf import EphysAlfCreator
    from phylib.io.merge import Merger
    from phylib.io.model import load_model

    if any((Path(path) / '_phy_curation_manifest.json').exists() for path in subdirs):
        raise click.ClickException(
            'Apply bounded curation to the complete sorting before ALF conversion.'
        )

    out_dir = Path(out_dir)

    if len(subdirs) >= 2:
        # Merge in the `merged` subdirectory inside the output directory.
        m = Merger(
            subdirs,
            out_dir / '_tmp_merged',
            **_config_execution_kwargs(Merger, allow_python_execution),
        )
        model = m.merge()
    else:
        model = load_model(
            Path(subdirs[0]) / 'params.py',
            **_config_execution_kwargs(load_model, allow_python_execution),
        )

    c = EphysAlfCreator(model)
    c.convert(out_dir, **_config_execution_kwargs(c.convert, allow_python_execution))


# ------------------------------------------------------------------------------
# Waveform extraction
# ------------------------------------------------------------------------------


@phycli.command('extract-waveforms')
@click.argument('params-path', type=click.Path(exists=True))
@click.argument('n_spikes_per_cluster', type=int, default=500)
@click.option('--nc', type=int, default=16)
@_python_execution_option
@click.pass_context
def template_extract_waveforms(
    ctx, params_path, n_spikes_per_cluster, nc=None, allow_python_execution=False
):  # pragma: no cover
    """Extract spike waveforms."""
    from phylib.io.model import load_model

    if (Path(params_path).parent / '_phy_curation_manifest.json').exists():
        raise click.ClickException(
            'Extract waveforms on the original source and regenerate bounded evidence; bounded package assets are immutable.'
        )

    model = load_model(params_path, **_config_execution_kwargs(load_model, allow_python_execution))
    model.save_spikes_subset_waveforms(
        max_n_spikes_per_template=n_spikes_per_cluster, max_n_channels=nc
    )
    model.close()
