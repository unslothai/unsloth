# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""rpds in plain Python, for jsonschema and referencing: Smart App Control refuses new rpds-py libraries."""

from collections.abc import Mapping, Set

__all__ = ["HashTrieMap", "HashTrieSet", "List"]


class HashTrieMap(Mapping):
    __slots__ = ("_items",)

    def __init__(
        self,
        value = (),
        /,
        **kwds,
    ):
        self._items = dict(value, **kwds)

    @classmethod
    def convert(cls, value, /):
        return value if isinstance(value, cls) else cls(value)

    @classmethod
    def fromkeys(
        cls,
        keys,
        value = None,
        /,
    ):
        return cls(dict.fromkeys(keys, value))

    def __contains__(self, key):
        return key in self._items

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __eq__(self, other):
        return self._items == other._items if isinstance(other, HashTrieMap) else NotImplemented

    def __hash__(self):
        return hash(frozenset(self._items.items()))

    def __repr__(self):
        return f"HashTrieMap({self._items!r})"

    def __reduce__(self):
        return type(self), (self._items,)

    def insert(self, key, value, /):
        return type(self)({**self._items, key: value})

    def update(self, *maps, **kwds):
        items = dict(self._items)
        for each in maps:
            items.update(each)
        items.update(kwds)
        return type(self)(items)

    def remove(self, key, /):
        items = dict(self._items)
        del items[key]
        return type(self)(items)

    def discard(self, key, /):
        return self.remove(key) if key in self._items else self


class HashTrieSet(Set):
    __slots__ = ("_items",)

    def __init__(self, value = (), /):
        self._items = frozenset(value)

    def __contains__(self, value):
        return value in self._items

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __hash__(self):
        return hash(self._items)

    def __repr__(self):
        return f"HashTrieSet({{{', '.join(map(repr, self._items))}}})"

    def __reduce__(self):
        return type(self), (list(self._items),)

    def insert(self, value, /):
        return type(self)(self._items | {value})

    def update(self, *iterables):
        return type(self)(self._items.union(*iterables))

    def remove(self, value, /):
        if value not in self._items:
            raise KeyError(value)
        return type(self)(self._items - {value})

    def discard(self, value, /):
        return type(self)(self._items - {value})

    def union(self, other, /):
        return self | other

    def intersection(self, other, /):
        return self & other

    def difference(self, other, /):
        return self - other

    def symmetric_difference(self, other, /):
        return self ^ other


class List:
    __slots__ = ("_items",)

    def __init__(self, *elements):
        self._items = tuple(elements[0] if len(elements) == 1 else elements)

    def __iter__(self):
        return iter(self._items)

    def __reversed__(self):
        return type(self)(self._items[::-1])

    def __len__(self):
        return len(self._items)

    def __eq__(self, other):
        return self._items == other._items if isinstance(other, List) else NotImplemented

    def __hash__(self):
        return hash(self._items)

    def __repr__(self):
        return f"List([{', '.join(map(repr, self._items))}])"

    def __reduce__(self):
        return type(self), (self._items,)

    @property
    def first(self):
        if not self._items:
            raise IndexError("empty list has no first element")
        return self._items[0]

    @property
    def rest(self):
        return type(self)(self._items[1:])

    def push_front(self, value, /):
        return type(self)((value, *self._items))

    def drop_first(self):
        if not self._items:
            raise IndexError("empty list has no first element")
        return self.rest
