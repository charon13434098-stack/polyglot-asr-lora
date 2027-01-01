"""Small stand-ins shared by tests, so the suite runs without `datasets` and `transformers`."""

from __future__ import annotations

import random
from typing import Any


class FakeTable:
    """The part of ``datasets.Dataset`` that the loaders and trainers use."""

    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = rows

    @property
    def column_names(self):
        return list(self._rows[0].keys()) if self._rows else []

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, key):
        return [row[key] for row in self._rows]

    def select(self, indices):
        return FakeTable([self._rows[i] for i in indices])

    def shuffle(self, seed=42):
        order = list(range(len(self._rows)))
        random.Random(seed).shuffle(order)
        return self.select(order)

    def remove_columns(self, names):
        return FakeTable([{k: v for k, v in row.items() if k not in set(names)} for row in self._rows])

    def rename_column(self, old, new):
        return FakeTable([{(new if k == old else k): v for k, v in row.items()} for row in self._rows])

    def add_column(self, name, values):
        return FakeTable([{**row, name: value} for row, value in zip(self._rows, values)])

    def cast_column(self, _name, _feature):
        return self

    def with_transform(self, _function):
        return self


def concatenate_tables(tables: list[FakeTable]) -> FakeTable:
    return FakeTable([row for table in tables for row in table])
