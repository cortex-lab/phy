import hashlib
import importlib.util
import io
import json
import tarfile
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

SPEC = importlib.util.spec_from_file_location(
    'ci_fixtures', Path(__file__).resolve().parents[1] / 'ci_fixtures.py'
)
cf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cf)
REV = '0123456789abcdef0123456789abcdef01234567'
FILES = {'template/params.py': b'dat_path = "x.dat"\n', 'kwik/example.dat': bytes(range(32))}


def make_tar(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for name, blob in files.items():
            info = tarfile.TarInfo(f'phy-data-{REV}/{name}')
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
    return buf.getvalue()


def http_error(code):
    return urllib.error.HTTPError('https://example.invalid/', code, 'error', {}, None)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    digests = {name: hashlib.sha256(blob).hexdigest() for name, blob in FILES.items()}
    (tmp_path / 'ci_fixtures.json').write_text(json.dumps({'revision': REV, 'files': digests}))
    return tmp_path


def run(home, *responses, cached=None):
    archive = home / '.cache' / 'phy-fixtures' / 'data.tar.gz'
    if cached is not None:
        archive.parent.mkdir(parents=True)
        archive.write_bytes(cached)
    effects = [r if isinstance(r, Exception) else io.BytesIO(r) for r in responses]
    urlopen, sleeps, error = mock.Mock(side_effect=effects), [], None
    try:
        cf.fetch(home / 'ci_fixtures.json', sleeps.append, urlopen)
    except Exception as e:
        error = e
    return urlopen.call_count, sleeps, archive, error


def installed(home):
    root = home / '.phy' / 'test_data'
    return {name: (root / name).read_bytes() for name in FILES} if root.exists() else None


def test_cache_hit_skips_download(home):
    calls, _, _, error = run(home, cached=make_tar(FILES))
    assert (calls, error, installed(home)) == (0, None, FILES)


def test_cache_miss_downloads_and_caches(home):
    calls, _, archive, error = run(home, make_tar(FILES))
    assert (calls, error, installed(home)) == (1, None, FILES)
    assert list(archive.parent.iterdir()) == [archive]


def test_corrupt_cache_is_replaced(home):
    good = make_tar(FILES)
    calls, _, archive, error = run(home, good, cached=b'not a tarball')
    assert (calls, error, installed(home), archive.read_bytes()) == (1, None, FILES, good)


def test_503_is_retried_with_backoff(home):
    calls, sleeps, _, error = run(home, http_error(503), http_error(503), make_tar(FILES))
    assert (calls, sleeps, error, installed(home)) == (3, [2, 4], None, FILES)


def test_retries_exhausted(home):
    calls, sleeps, archive, error = run(
        home, http_error(503), urllib.error.URLError('down'), http_error(503)
    )
    assert (calls, sleeps, getattr(error, 'code', None)) == (3, [2, 4], 503)
    assert list(archive.parent.iterdir()) == [] and installed(home) is None


def test_bad_checksum_rejected_before_install(home):
    bad = make_tar({**FILES, 'kwik/example.dat': b'tampered'})
    calls, _, archive, error = run(home, bad, cached=bad)
    assert calls == 1 and 'checksum mismatch' in str(error)
    assert not archive.exists() and installed(home) is None
