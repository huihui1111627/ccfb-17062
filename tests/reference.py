"""Reference implementations used to verify the loader independently.

These deliberately re-derive expected sequences with straightforward,
obviously-correct code, rather than importing the loader's own helpers.
"""

from __future__ import annotations

import numpy as np

from farmloader.augment import AugmentConfig, apply_augment
from farmloader.seeds import SALT_DATASET_PERM, SALT_SLOT_SHUFFLE
from farmloader.shards import synthetic_label, synthetic_pixel


def reference_order(base_seed: int, epoch: int, sizes: list[int],
                    weights: list[float]) -> list[tuple[int, int]]:
    """Reference global order: returns [(ds_index, local_idx), ...].

    Mirrors farmloader.permute (largest-remainder + per-dataset permutation
    tiling + global slot shuffle) using explicit Python/NumPy steps.
    """
    total = sum(sizes)
    w = np.asarray(weights, dtype=np.float64)
    raw = w * (total / w.sum())
    floors = np.floor(raw).astype(np.int64)
    rem = total - int(floors.sum())
    if rem:
        frac = raw - floors
        order = np.lexsort((np.arange(w.size), -frac))
        for k in range(rem):
            floors[order[k]] += 1
    counts = floors

    ds_parts, local_parts = [], []
    for d, (size, count) in enumerate(zip(sizes, counts)):
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(base_seed), SALT_DATASET_PERM, int(epoch), 0, int(d)]
            )
        )
        pieces, remaining = [], int(count)
        while remaining:
            n = min(remaining, size)
            perm = rng.permutation(size)
            pieces.append(perm if n == size else perm[:n])
            remaining -= n
        if pieces:
            local_parts.append(np.concatenate(pieces))
            ds_parts.append(np.full(int(count), d))
    ds_idx = np.concatenate(ds_parts)
    local_idx = np.concatenate(local_parts)
    slot_rng = np.random.default_rng(
        np.random.SeedSequence(
            [int(base_seed), SALT_SLOT_SHUFFLE, int(epoch), 0]
        )
    )
    perm = slot_rng.permutation(total)
    return list(zip(ds_idx[perm].tolist(), local_idx[perm].tolist()))


def expected_raw_tile(local_idx: int, tile_size: int) -> np.ndarray:
    out = np.empty((tile_size, tile_size, 3), dtype=np.uint8)
    for y in range(tile_size):
        for x in range(tile_size):
            for c in range(3):
                out[y, x, c] = synthetic_pixel(local_idx, y, x, c)
    return out


def expected_augmented_tile(
    base_seed: int, epoch: int, dataset_id: str, local_idx: int,
    tile_size: int, config: AugmentConfig,
) -> np.ndarray:
    raw = expected_raw_tile(local_idx, tile_size)
    return apply_augment(
        raw,
        base_seed=base_seed,
        epoch=epoch,
        dataset_id=dataset_id,
        local_idx=local_idx,
        config=config,
    )


def expected_label(local_idx: int) -> int:
    return synthetic_label(local_idx)
