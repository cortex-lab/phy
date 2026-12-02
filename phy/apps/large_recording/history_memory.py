"""Conservative admission for history-owned Python working representations.

This is an allocation model, not an RSS limit: caller arrays, interpreter/allocator
arenas and mmap residency are outside it. Reject before decoding or compiling,
including adversarial DAGs whose small wire form expands exponentially.
"""

import json

WORKING_BYTES = 64 * 1024 * 1024
# Reserve concurrent wire buffers, decoded objects, writer copies, hash/JSON
# temporaries and graph bookkeeping. Deliberately much larger than wire size.
METADATA_FACTOR = 512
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
    fixed = wire_admission(encoded_size(catalog), memory_bytes, reserved=reserved)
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
