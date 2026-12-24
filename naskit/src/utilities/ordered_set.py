from collections.abc import MutableSet


class OrderedSet(MutableSet):
    """
    A set that iterates in insertion order.

    The iteration order of a built-in :obj:`set` of classes depends on object
    addresses, so it changes between processes. Anything that is sampled from
    must iterate in a fixed order for a random seed to be reproducible.
    """

    def __init__(self, iterable=()):
        self._items = dict.fromkeys(iterable)

    def __contains__(self, item):
        return item in self._items

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def add(self, item):
        self._items[item] = None

    def discard(self, item):
        self._items.pop(item, None)

    def __repr__(self):
        return f'{type(self).__name__}({list(self._items)})'
