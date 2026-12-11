"""Category-stratified record-level train/test splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

INCLUDED_CATEGORIES = (
    "chain",
    "naphthalimide",
    "triphenylamine",
    "carbazole",
    "bithiophene",
    "monocyclic",
)


def test_count(category_size: int) -> int:
    if category_size <= 10:
        return 1
    if category_size <= 20:
        return 2
    if category_size <= 30:
        return 3
    if category_size <= 40:
        return 4
    if category_size <= 50:
        return 5
    return 6


def category_stratified_split(table: pd.DataFrame, rng=np.random):
    train_indices, test_indices = [], []
    for category in INCLUDED_CATEGORIES:
        indices = table.index[table.structural_category == category].to_numpy()
        if not len(indices):
            continue
        selected = rng.choice(indices, size=test_count(len(indices)), replace=False)
        test_indices.extend(selected.tolist())
        selected_set = set(selected.tolist())
        train_indices.extend(index for index in indices if index not in selected_set)
    return np.asarray(train_indices, dtype=int), np.asarray(test_indices, dtype=int)
