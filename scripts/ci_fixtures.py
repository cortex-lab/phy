"""Fetch and verify phy-data test fixtures for GitHub Actions (stdlib only)."""

import hashlib
import http.client
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

URL = 'https://codeload.github.com/kwikteam/phy-data/tar.gz/{revision}'
MANIFEST = Path(__file__).resolve().with_name('ci_fixtures.json')
ATTEMPTS, TIMEOUT = 3, 60
TRANSIENT_CODES = {408, 425, 429, 500, 502, 503, 504}
NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError)
BAD_ARCHIVE = (tarfile.TarError, EOFError, OSError, ValueError, zlib.error)


def load_manifest(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    revision, files = data['revision'], data['files']
    if len(revision) != 40 or set(revision) - set('0123456789abcdef'):
        raise ValueError(f'invalid revision: {revision!r}')
    for name in files:
        if '\\' in name or any(part in ('', '.', '..') for part in name.split('/')):
            raise ValueError(f'unsafe manifest path: {name!r}')
    return revision, {name: digest.lower() for name, digest in files.items()}


def atomic_write(target, write):
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f'.{target.name}.', suffix='.part')
    try:
        with os.fdopen(fd, 'wb') as f:
            write(f)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def download(url, dest, sleep=time.sleep, opener=urllib.request.urlopen):
    def copy(f):
        with opener(url, timeout=TIMEOUT) as response:
            shutil.copyfileobj(response, f)

    for attempt in range(1, ATTEMPTS + 1):
        try:
            return atomic_write(dest, copy)
        except NETWORK_ERRORS as e:
            code = getattr(e, 'code', None)
            if attempt == ATTEMPTS or (code is not None and code not in TRANSIENT_CODES):
                raise
            print(f'download attempt {attempt} failed: {e}; retrying', file=sys.stderr)
            sleep(min(2**attempt, 10))


def read_verified(archive, revision, files):
    prefix, found = f'phy-data-{revision}/', {}
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            name = member.name[len(prefix) :] if member.name.startswith(prefix) else None
            if name not in files:
                continue
            # The largest pinned fixture is 20.4 MB. Bound reads even on cache hits.
            if not member.isreg() or name in found or member.size > 32 * 1024**2:
                raise ValueError(f'unexpected archive member: {member.name}')
            found[name] = tar.extractfile(member).read()
    missing = sorted(set(files) - set(found))
    if missing:
        raise ValueError(f'missing from archive: {missing}')
    for name, blob in found.items():
        if hashlib.sha256(blob).hexdigest() != files[name]:
            raise ValueError(f'checksum mismatch: {name}')
    return found


def fetch(manifest=MANIFEST, sleep=time.sleep, opener=urllib.request.urlopen):
    revision, files = load_manifest(manifest)
    archive = Path.home() / '.cache' / 'phy-fixtures' / 'data.tar.gz'
    data = None
    if archive.is_file():
        try:
            data = read_verified(archive, revision, files)
        except BAD_ARCHIVE as e:
            print(f'discarding cached archive: {e}', file=sys.stderr)
            archive.unlink()
    if data is None:
        download(URL.format(revision=revision), archive, sleep, opener)
        try:
            data = read_verified(archive, revision, files)
        except BAD_ARCHIVE:
            archive.unlink()
            raise
    root = Path.home() / '.phy' / 'test_data'
    for name, blob in data.items():
        atomic_write(root.joinpath(*name.split('/')), lambda f, blob=blob: f.write(blob))
    print(f'installed {len(data)} fixture files from phy-data@{revision[:12]}')


if __name__ == '__main__':
    fetch()
