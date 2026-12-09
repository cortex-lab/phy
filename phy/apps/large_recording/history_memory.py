"""Conservative admission for history-owned Python working representations.

This is an allocation model, not an RSS limit: caller arrays, interpreter/allocator
arenas and mmap residency are outside it. Reject before decoding or compiling,
including adversarial DAGs whose small wire form expands exponentially.
"""

import json
import os
import re
import sys

# The smallest default: the fixed limit of earlier versions.
WORKING_BYTES = 64 * 1024 * 1024
HISTORY_MEMORY_BYTES = 8 * 1024**3
HISTORY_MEMORY_UNKNOWN = 512 * 1024**2
HISTORY_MEMORY_ENV = 'PHY_HISTORY_MEMORY_BYTES'
# Pre-decode bound for one JSON representation and its input buffers.
# Once decoded, charge actual object graphs and simultaneous copies below.
METADATA_FACTOR = 48
# Descendant lists, node sets, validation decision sets, runtime token lists,
# compatibility views, temporary unions/intersections/sorts and their integers.
MEMBERSHIP_BYTES = 2048
BASE_BYTES = 1024 * 1024


def encoded_size(value):
    return sum(
        len(s.encode('utf8'))
        for s in json.JSONEncoder(sort_keys=True, separators=(',', ':')).iterencode(value)
    )


def history_memory_budget(memory_bytes=None):
    """The working-memory budget of parent-history reading and writing, in bytes.

    An explicit positive value is used as given. Otherwise PHY_HISTORY_MEMORY_BYTES,
    if set; otherwise one eighth of available memory (including cgroup limits),
    capped at 8 GiB and never below the earlier fixed 64 MiB; 512 MiB when
    available memory is unknown. A history's working representation grows with
    the number of merges and splits it records, not with the recording length.
    """
    if memory_bytes is None:
        override = os.environ.get(HISTORY_MEMORY_ENV)
        if override is not None:
            try:
                memory_bytes = int(override)
            except ValueError:
                raise ValueError(f'{HISTORY_MEMORY_ENV} must be a positive byte limit.') from None
        else:
            memory_bytes = _default_history_budget()
    if isinstance(memory_bytes, bool) or not isinstance(memory_bytes, int) or memory_bytes <= 0:
        raise ValueError('History memory admission requires a positive byte limit.')
    return memory_bytes


_DEFAULT_BUDGET = []


def _default_history_budget():
    # Measured once per process: admission runs in tight loops.
    if not _DEFAULT_BUDGET:
        from .automatic_preparation import available_resources

        _, available = available_resources()
        _DEFAULT_BUDGET.append(
            HISTORY_MEMORY_UNKNOWN
            if available is None
            else max(WORKING_BYTES, min(HISTORY_MEMORY_BYTES, available // 8))
        )
    return _DEFAULT_BUDGET[0]


def require(amount, memory_bytes=None):
    memory_bytes = history_memory_budget(memory_bytes)
    if amount > memory_bytes:
        raise ValueError(
            f'History working memory admission budget exceeded: this step needs more than '
            f'{amount:,} bytes and the limit is {memory_bytes:,} bytes. Raise the limit '
            f'with {HISTORY_MEMORY_ENV} (apply-curation: --parent-history-memory-bytes).'
        )
    return amount


def wire_admission(size, memory_bytes=None, *, reserved=0):
    return require(BASE_BYTES + size * METADATA_FACTOR + reserved, memory_bytes)


def object_admission(value, memory_bytes=None, *, reserved=0, wire_bytes=None):
    """Four concurrent Python views plus wire/hash buffers and sizing scratch."""
    from ._immutable import retained_bytes

    wire_bytes = encoded_size(value) if wire_bytes is None else wire_bytes
    return require(
        BASE_BYTES + retained_bytes(value) * 4 + wire_bytes * 3 + reserved,
        memory_bytes,
    )


def canonicalize_history_strings(value, memory_bytes=None, *, resident=None):
    """Share equal string values within one decoded history catalog.

    The bounded local pool avoids process-global interning. Its dictionary
    overhead is admitted against the still-live decoded representation before
    canonicalization; pre-decode JSON admission remains unchanged.
    """
    from ._immutable import retained_bytes

    memory_bytes = history_memory_budget(memory_bytes)
    owner = value if resident is None else resident
    baseline = retained_bytes(owner)
    pool = {}
    require(BASE_BYTES + baseline + sys.getsizeof(pool) + 128, memory_bytes)

    def intern(text):
        canonical = pool.get(text)
        if canonical is not None:
            return canonical
        # A dict resize briefly retains old and new tables. Reserving four
        # times the current table plus slack bounds both growth and that peak
        # before the insertion allocates either table.
        require(BASE_BYTES + baseline + 4 * sys.getsizeof(pool) + 256, memory_bytes)
        pool[text] = text
        return text

    def visit(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if isinstance(child, str):
                    canonical = intern(child)
                    if canonical is not child:
                        item[key] = canonical
                elif isinstance(child, (dict, list)):
                    visit(child)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                if isinstance(child, str):
                    canonical = intern(child)
                    if canonical is not child:
                        item[index] = canonical
                elif isinstance(child, (dict, list)):
                    visit(child)

    visit(value)
    return value


def admission(catalog, memory_bytes=None, *, reserved=0):
    """Count expansion using scalar lengths before allocating any memberships.

    Counts include multiplicity, so malformed overlaps and shared-subgraph DAGs
    cannot evade admission by later collapsing into a smaller set.
    """
    from .history_v2 import atom_order, node_order

    memory_bytes = history_memory_budget(memory_bytes)
    if 'atoms' not in catalog and 'nodes' not in catalog:
        # Standalone codec descriptors have no DAG/runtime/writer copies. Reserve
        # decoded metadata plus serialization scratch, rather than six catalog
        # representations. This keeps full uint16 codec dictionaries practical.
        return require(BASE_BYTES + encoded_size(catalog) * 64 + reserved, memory_bytes)
    fixed = object_admission(catalog, memory_bytes, reserved=reserved)
    atom_lengths, node_lengths = {}, {}
    cells = 0
    for key in reversed(atom_order(catalog['atoms'])):
        children = catalog['atoms'][key]['children']
        if any(c not in atom_lengths for c in children):
            raise ValueError('History atom refinement edge mismatch.')
        length = sum(atom_lengths[c] for c in children) if children else 1
        cells += length
        require(fixed + cells * MEMBERSHIP_BYTES, memory_bytes)
        atom_lengths[key] = length
    nodes = catalog.get('nodes', {})
    for key in node_order(nodes):
        node = nodes[key]
        length = (
            sum(node_lengths[p] for p in node['parts'])
            if node['parts']
            else sum(atom_lengths.get(a, 0) for a in node['atoms'])
        )
        cells += length
        require(fixed + cells * MEMBERSHIP_BYTES, memory_bytes)
        node_lengths[key] = length
    return fixed + cells * MEMBERSHIP_BYTES


# Alternatives have no nested variable repetitions. Unescaped strings and
# primitive tokens scan in C without building an input-sized token collection.
_JSON_TOKEN = re.compile(rb'"[^"\\]*"|["\[{:,]|[^\t\n\r \]},:]+')


def json_admission(raw, memory_bytes=None, *, reserved=0):
    """Admit JSON containers/strings before decoding, without building a second tree.

    Container and dictionary-entry charges exceed CPython's allocation sizes.
    String bounds cover Unicode storage and escaped input; wire buffers include
    the decoder's temporary complete text. Invalid syntax is still rejected by
    json.loads, after the same allocation admission.
    """
    memory_bytes = history_memory_budget(memory_bytes)
    size = len(raw)
    charge = BASE_BYTES + reserved + size * (2 if raw.isascii() else 5)
    require(charge, memory_bytes)
    i = 0
    while i < size:
        for token in _JSON_TOKEN.finditer(raw, i):
            start, end = token.span()
            char = raw[start]
            if char == 34:
                if end - start > 1:
                    # No escapes: omit the closing quote exactly as before.
                    charge += 144 + (end - start - 1) * 4
                else:
                    # Restart tokenization after the bounded escape scanner.
                    # Regex repetitions of escaped units could allocate match
                    # scratch proportional to every escape before admission.
                    i = end
                    while i < size and raw[i] != 34:
                        i += 2 if raw[i] == 92 else 1
                    charge += 144 + (i - start) * 4
                    i += 1
                    require(charge, memory_bytes)
                    break
            elif char in (91, 123):
                charge += 144
            elif char == 58:
                charge += 192
            elif char == 44:
                charge += 16
            else:
                charge += 80 + (end - start) * 4
            if charge > memory_bytes:
                require(charge, memory_bytes)
        else:
            break
    return charge


def decode_json(raw, memory_bytes=None, *, reserved=0):
    json_admission(raw, memory_bytes, reserved=reserved)
    return json.loads(raw)


def read_json(path, memory_bytes=None, *, metadata_bytes=16 * 1024**2, reserved=0):
    """Bound the byte read before decoding a catalog or selected manifest."""
    before = path.stat()
    size = before.st_size
    if size > metadata_bytes:
        raise ValueError('History metadata input admission budget exceeded.')
    require(BASE_BYTES + size + reserved, memory_bytes)
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        raw = stream.read(size + 1)
        after = os.fstat(stream.fileno())

    # Windows path-stat and descriptor-stat identities/times can differ. Each
    # authority must remain stable within its own before/after epoch.
    def signature(stat):
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    if (
        len(raw) != size
        or opened.st_size != size
        or signature(opened) != signature(after)
        or signature(before) != signature(path.stat())
    ):
        raise ValueError('History metadata changed during input admission.')
    return decode_json(raw, memory_bytes, reserved=reserved)


MANIFEST_WIRE_BYTES = 16 * 1024**2
MANIFEST_MEMORY_BYTES = 512 * 1024**2
MANIFEST_MEMORY_ENV = 'PHY_MANIFEST_MEMORY_BYTES'


def manifest_memory_budget(memory_bytes=None):
    """Bound manifest decoding separately from history DAG expansion.

    Defaults reserve at most one eighth of available memory (including cgroups),
    capped at 512 MiB; unknown availability uses 128 MiB. An explicit byte limit,
    or PHY_MANIFEST_MEMORY_BYTES, replaces that default, but never spends more
    than one quarter of known available memory. The structural decoder charge,
    rather than a universal wire multiplier, determines whether an input fits.
    """
    from .automatic_preparation import available_resources

    _, available = available_resources()
    if memory_bytes is None:
        override = os.environ.get(MANIFEST_MEMORY_ENV)
        if override is not None:
            try:
                memory_bytes = int(override)
            except ValueError:
                raise ValueError(f'{MANIFEST_MEMORY_ENV} must be a positive byte limit.') from None
        else:
            memory_bytes = (
                min(MANIFEST_MEMORY_BYTES, available // 8)
                if available is not None
                else 128 * 1024**2
            )
    if isinstance(memory_bytes, bool) or not isinstance(memory_bytes, int) or memory_bytes <= 0:
        raise ValueError('Manifest memory admission requires a positive byte limit.')
    return min(memory_bytes, max(1, available // 4)) if available is not None else memory_bytes


def manifest_admission(raw, memory_bytes=None, *, metadata_bytes=MANIFEST_WIRE_BYTES):
    """Preflight serialized metadata without decoding or changing history caps."""
    if len(raw) > metadata_bytes:
        raise ValueError('Manifest metadata input admission budget exceeded.')
    return json_admission(raw, manifest_memory_budget(memory_bytes))


def read_manifest(path, memory_bytes=None, *, metadata_bytes=MANIFEST_WIRE_BYTES):
    """Read a bounded manifest with structural allocation and file-change guards."""
    return read_json(path, manifest_memory_budget(memory_bytes), metadata_bytes=metadata_bytes)
