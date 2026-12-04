"""Conservative admission for history-owned Python working representations.

This is an allocation model, not an RSS limit: caller arrays, interpreter/allocator
arenas and mmap residency are outside it. Reject before decoding or compiling,
including adversarial DAGs whose small wire form expands exponentially.
"""

import json
import sys

WORKING_BYTES = 64 * 1024 * 1024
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


def require(amount, memory_bytes=WORKING_BYTES):
    if amount > memory_bytes:
        raise ValueError('History working memory admission budget exceeded.')
    return amount


def wire_admission(size, memory_bytes=WORKING_BYTES, *, reserved=0):
    return require(BASE_BYTES + size * METADATA_FACTOR + reserved, memory_bytes)


def object_admission(value, memory_bytes=WORKING_BYTES, *, reserved=0, wire_bytes=None):
    """Four concurrent Python views plus wire/hash buffers and sizing scratch."""
    from ._immutable import retained_bytes

    wire_bytes = encoded_size(value) if wire_bytes is None else wire_bytes
    return require(
        BASE_BYTES + retained_bytes(value) * 4 + wire_bytes * 3 + reserved,
        memory_bytes,
    )


def canonicalize_history_strings(value, memory_bytes=WORKING_BYTES, *, resident=None):
    """Share equal string values within one decoded history catalog.

    The bounded local pool avoids process-global interning. Its dictionary
    overhead is admitted against the still-live decoded representation before
    canonicalization; pre-decode JSON admission remains unchanged.
    """
    from ._immutable import retained_bytes

    owner = value if resident is None else resident
    baseline = retained_bytes(owner)
    pool = {}
    require(BASE_BYTES + baseline + 2 * sys.getsizeof(pool) + 256, memory_bytes)

    def visit(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if isinstance(child, str):
                    canonical = pool.get(child)
                    if canonical is None:
                        pool[child] = child
                        require(
                            BASE_BYTES + baseline + 2 * sys.getsizeof(pool) + 256,
                            memory_bytes,
                        )
                    elif canonical is not child:
                        item[key] = canonical
                elif isinstance(child, (dict, list)):
                    visit(child)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                if isinstance(child, str):
                    canonical = pool.get(child)
                    if canonical is None:
                        pool[child] = child
                        require(
                            BASE_BYTES + baseline + 2 * sys.getsizeof(pool) + 256,
                            memory_bytes,
                        )
                    elif canonical is not child:
                        item[index] = canonical
                elif isinstance(child, (dict, list)):
                    visit(child)

    visit(value)
    return value


def admission(catalog, memory_bytes=WORKING_BYTES, *, reserved=0):
    """Count expansion using scalar lengths before allocating any memberships.

    Counts include multiplicity, so malformed overlaps and shared-subgraph DAGs
    cannot evade admission by later collapsing into a smaller set.
    """
    from .history_v2 import atom_order, node_order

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


def decode_json(raw, memory_bytes=WORKING_BYTES, *, reserved=0):
    """Admit JSON containers/strings before decoding, without building a second tree.

    Container and dictionary-entry charges exceed CPython's allocation sizes.
    String bounds cover Unicode storage and escaped input; wire buffers include
    the decoder's temporary complete text. Invalid syntax is still rejected by
    json.loads, after the same allocation admission.
    """
    size = len(raw)
    charge = BASE_BYTES + reserved + size * (2 if raw.isascii() else 5)
    i = 0
    while i < size:
        char = raw[i]
        if char == 34:
            start = i
            i += 1
            while i < size and raw[i] != 34:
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
            while i + 1 < size and raw[i + 1] not in (9, 10, 13, 32, 44, 58, 93, 125):
                i += 1
            charge += 80 + (i - start + 1) * 4
        require(charge, memory_bytes)
        i += 1
    return json.loads(raw)


def read_json(path, memory_bytes=WORKING_BYTES, *, metadata_bytes=16 * 1024**2, reserved=0):
    """Bound the byte read before decoding a catalog or selected manifest."""
    size = path.stat().st_size
    if size > metadata_bytes:
        raise ValueError('History metadata input admission budget exceeded.')
    require(BASE_BYTES + size + reserved, memory_bytes)
    with path.open('rb') as stream:
        raw = stream.read(size + 1)
    if len(raw) != size:
        raise ValueError('History metadata changed during input admission.')
    return decode_json(raw, memory_bytes, reserved=reserved)
