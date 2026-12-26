"""Retained allocation accounting preserves shared and non-JSON object semantics."""

import json
import sys
from dataclasses import dataclass, is_dataclass

import pytest

from phy.apps.large_recording._immutable import freeze, retained_bytes


def original_retained_bytes(*values):
    pending, seen, total = list(values), set(), 0
    while pending:
        value = pending.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        total += sys.getsizeof(value)
        if isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif is_dataclass(value):
            pending.append(vars(value))
    return total


@pytest.mark.parametrize(
    'value',
    [
        None,
        1,
        True,
        'string',
        [],
        {},
        [[], {}],
        {'a': [1, 2, None, 'nested']},
        (['a'], {'b': {1, 2}}),
        freeze({'a': [1, 2], 'b': {'c': 4}}),
    ],
)
def test_primitive_fast_path_preserves_retained_bytes(value):
    assert retained_bytes(value) == original_retained_bytes(value)


def test_shared_containers_cycles_and_resident_dataclasses():
    @dataclass
    class Resident:
        value: object

    shared = [123456, {'message': 'resident'}]
    resident = Resident(shared)
    value = {'same': shared, 'resident': resident, 'set': frozenset([3, 5])}
    shared.append(value)
    assert retained_bytes(shared, value, resident) == original_retained_bytes(
        shared, value, resident
    )


def test_catalog_keys_shared_by_json_decoder_are_counted_once():
    raw = json.dumps(
        {'records': {str(i): {'sha256': 'x' * 64, 'offset': i} for i in range(1000)}}
    ).encode()
    value = json.loads(raw)
    assert retained_bytes(raw, value) == original_retained_bytes(raw, value)
    frozen = freeze(value)
    assert retained_bytes(raw, frozen) == original_retained_bytes(raw, frozen)


def test_dataclass_primitive_subclass_still_includes_its_dictionary():
    @dataclass
    class Number(int):
        detail: object

    value = Number(12)
    value.detail = ['retained non-integer payload']
    assert retained_bytes(value) == original_retained_bytes(value)
