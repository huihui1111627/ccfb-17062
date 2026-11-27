"""Global logical sample order: mixing across datasets and per-epoch permutation.

The output of :func:`build_global_order` is the *logical* training-visible
sequence of an epoch. It is computed without any knowledge of nodes, workers
or shard layout, which is property (1) of the design contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .seeds import SALT_DATASET_PERM, SALT_SLOT_SHUFFLE

# A history entry records one contiguous segment of a (possibly replanned)
# epoch: (start, end, weights, replan_seq, counts, planned_length).
# ``planned_length`` is the length fed to the RNG when the segment was first
# generated; a segment later truncated by a replan keeps its original
# planned_length so rebuild can regenerate the full permutation and slice it.
HistoryEntry = tuple[int, int, tuple[float, ...], int, tuple[int, ...], int]


@dataclass(frozen=True)
class DatasetSpec:
    """Everything the permutation layer needs to know about one dataset."""

    dataset_id: str
    size: int  # number of samples (tiles) in the dataset

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"dataset {self.dataset_id!r} must have a positive size")


@dataclass
class GlobalOrder:
    """One epoch's logical sample sequence.

    Attributes
    ----------
    datasets:
        Dataset specs, indexed by ``ds_indices`` values.
    counts:
        Slots each dataset was apportioned in the *latest* plan segment.
    ds_indices / local_indices:
        Equal-length int64 arrays. Position ``p`` reads sample
        ``local_indices[p]`` of dataset ``datasets[ds_indices[p]]``.
    weights:
        Mix weights in effect for the latest plan segment.
    replan_seq:
        0 for a fresh epoch, incremented on every mid-epoch weight change.
    history:
        Deterministic description of every plan segment, sufficient to
        rebuild the whole order from scratch (used by checkpoint resume).
    """

    datasets: list[DatasetSpec]
    counts: np.ndarray
    ds_indices: np.ndarray
    local_indices: np.ndarray
    weights: tuple[float, ...]
    replan_seq: int = 0
    history: list[HistoryEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.ds_indices.shape[0])

    def uid(self, pos: int) -> str:
        d = int(self.ds_indices[pos])
        return f"{self.datasets[d].dataset_id}:{int(self.local_indices[pos])}"

    def dataset_id(self, pos: int) -> str:
        return self.datasets[int(self.ds_indices[pos])].dataset_id

    def local_idx(self, pos: int) -> int:
        return int(self.local_indices[pos])


def apportion(total: int, weights: tuple[float, ...] | list[float]) -> np.ndarray:
    """Split ``total`` slots by weight using the largest-remainder (Hamilton)
    method.

    Counts always sum exactly to ``total``. Rounding is deterministic: after
    handing out every integer floor, remaining slots go to the largest
    fractional parts, ties broken by ascending dataset index — no RNG, no
    dict-ordering dependence.
    """
    w = np.asarray(weights, dtype=np.float64)
    if total < 0:
        raise ValueError("total must be non-negative")
    if w.size == 0:
        raise ValueError("at least one dataset weight is required")
    if np.any(w < 0):
        raise ValueError("mix weights must be non-negative")
    if not np.any(w > 0):
        raise ValueError("at least one mix weight must be positive")
    if total == 0:
        return np.zeros(w.shape, dtype=np.int64)

    raw = w * (total / float(w.sum()))
    floors = np.floor(raw).astype(np.int64)
    remainder = total - int(floors.sum())
    if remainder:
        frac = raw - floors
        # lexsort: primary key fraction (-frac => descending), tie broken by
        # ascending dataset index.
        order = np.lexsort((np.arange(w.size), -frac))
        for k in range(remainder):
            floors[order[k]] += 1
    return floors


def _slot_shuffle_rng(
    base_seed: int, epoch: int, replan_seq: int
) -> np.random.Generator:
    """RNG that interleaves dataset identities inside one plan segment."""
    seq = np.random.SeedSequence(
        [int(base_seed), SALT_SLOT_SHUFFLE, int(epoch), int(replan_seq)]
    )
    return np.random.default_rng(seq)


def _dataset_rng(
    base_seed: int, epoch: int, replan_seq: int, ds_index: int
) -> np.random.Generator:
    """RNG drawing one dataset's local indices inside one plan segment."""
    seq = np.random.SeedSequence(
        [
            int(base_seed),
            SALT_DATASET_PERM,
            int(epoch),
            int(replan_seq),
            int(ds_index),
        ]
    )
    return np.random.default_rng(seq)


def _draw_dataset(rng: np.random.Generator, size: int, count: int) -> np.ndarray:
    """Draw ``count`` shuffled local indices from a dataset of ``size`` items.

    Repeated full permutations are tiled, so an up-sampled dataset never
    repeats an index inside one permutation pass and two adjacent passes are
    independently shuffled.
    """
    if count == 0:
        return np.empty(0, dtype=np.int64)
    pieces: list[np.ndarray] = []
    remaining = count
    while remaining > 0:
        n = min(remaining, size)
        perm = rng.permutation(size)
        pieces.append(perm if n == size else perm[:n])
        remaining -= n
    return np.concatenate(pieces).astype(np.int64, copy=False)


def _plan_segment(
    base_seed: int,
    epoch: int,
    replan_seq: int,
    datasets: list[DatasetSpec],
    weights: tuple[float, ...],
    length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ds_indices, local_indices, counts) for one plan segment."""
    counts = apportion(length, weights)
    ds_parts: list[np.ndarray] = []
    local_parts: list[np.ndarray] = []
    for d, (spec, count) in enumerate(zip(datasets, counts)):
        c = int(count)
        if c == 0:
            continue
        rng = _dataset_rng(base_seed, epoch, replan_seq, d)
        locals_ = _draw_dataset(rng, spec.size, c).astype(np.int64, copy=False)
        local_parts.append(locals_)
        ds_parts.append(np.full(c, d, dtype=np.int64))
    if not ds_parts:
        raise RuntimeError(
            "mix plan produced zero slots for every dataset; check weights"
        )
    ds_indices = np.concatenate(ds_parts).astype(np.int64, copy=False)
    local_indices = np.concatenate(local_parts).astype(np.int64, copy=False)
    # Interleave datasets: global slot shuffle for this segment.
    shuffle_rng = _slot_shuffle_rng(base_seed, epoch, replan_seq)
    order = shuffle_rng.permutation(length)
    return ds_indices[order], local_indices[order], counts


def build_global_order(
    base_seed: int,
    epoch: int,
    datasets: list[DatasetSpec],
    weights: tuple[float, ...] | list[float],
    epoch_length: int | None = None,
) -> GlobalOrder:
    """Build the deterministic logical order of a fresh epoch.

    Parameters
    ----------
    epoch_length:
        Number of slots in the epoch. Defaults to the total dataset size
        (``sum(s.size)``), which with weights proportional to dataset sizes
        makes each dataset contribute exactly its full sample set once.
    """
    weights = tuple(float(w) for w in weights)
    if len(weights) != len(datasets):
        raise ValueError("one weight per dataset is required")
    total = int(epoch_length) if epoch_length is not None else sum(
        s.size for s in datasets
    )
    if total <= 0:
        raise ValueError("epoch must contain at least one sample")

    ds_indices, local_indices, counts = _plan_segment(
        base_seed, epoch, 0, datasets, weights, total
    )
    history: list[HistoryEntry] = [
        (0, total, weights, 0, tuple(int(c) for c in counts), total)
    ]
    return GlobalOrder(
        datasets=datasets,
        counts=counts,
        ds_indices=ds_indices,
        local_indices=local_indices,
        weights=weights,
        replan_seq=0,
        history=history,
    )


def build_remaining_order(
    base_seed: int,
    epoch: int,
    prefix: GlobalOrder,
    new_weights: tuple[float, ...] | list[float],
    consumed: int,
) -> GlobalOrder:
    """Replan the unconsumed suffix of an epoch with new mix weights.

    The already-consumed prefix is preserved verbatim. The suffix of length
    ``len(prefix) - consumed`` is planned as a fresh segment with the next
    ``replan_seq``, so the RNG streams differ from every earlier segment and
    remain reproducible on resume.
    """
    new_weights = tuple(float(w) for w in new_weights)
    if not (0 <= consumed <= len(prefix)):
        raise ValueError("consumed cursor outside the epoch")
    remaining = len(prefix) - consumed
    if remaining == 0:
        raise ValueError("no samples remain to replan")

    replan_seq = prefix.replan_seq + 1
    ds_suffix, local_suffix, counts = _plan_segment(
        base_seed, epoch, replan_seq, prefix.datasets, new_weights, remaining
    )
    ds_indices = np.concatenate(
        [prefix.ds_indices[:consumed], ds_suffix]
    ).astype(np.int64, copy=False)
    local_indices = np.concatenate(
        [prefix.local_indices[:consumed], local_suffix]
    ).astype(np.int64, copy=False)
    # Rebase history so segments stay contiguous and non-overlapping: the
    # final pre-replan segment is truncated at the cursor, then the freshly
    # planned suffix is appended as its own segment. Without this truncation
    # the old full-epoch segment and the new suffix segment would overlap,
    # double-counting samples on rebuild.
    history = list(prefix.history)
    (last_start, _last_end, last_w, last_seq,
     last_counts, last_planned) = history[-1]
    if not (last_start <= consumed <= _last_end):
        raise RuntimeError("replan cursor lies outside the final history segment")
    if consumed > last_start:
        # Truncate the final segment at the cursor but keep its original
        # planned_length: rebuild regenerates the full permutation, then
        # slices [0, consumed-start), which is byte-identical to the prefix.
        history[-1] = (
            last_start,
            consumed,
            last_w,
            last_seq,
            last_counts,
            last_planned,
        )
    history.append(
        (
            consumed,
            len(prefix),
            new_weights,
            replan_seq,
            tuple(int(c) for c in counts),
            remaining,
        )
    )
    return GlobalOrder(
        datasets=prefix.datasets,
        counts=counts,
        ds_indices=ds_indices,
        local_indices=local_indices,
        weights=new_weights,
        replan_seq=replan_seq,
        history=history,
    )


def rebuild_order(
    base_seed: int,
    epoch: int,
    datasets: list[DatasetSpec],
    history: list[HistoryEntry],
) -> GlobalOrder:
    """Reconstruct a full (possibly replanned) order from checkpoint history."""
    if not history:
        raise ValueError("cannot rebuild an order without history")
    ds_parts: list[np.ndarray] = []
    local_parts: list[np.ndarray] = []
    latest_weights: tuple[float, ...] = history[-1][2]
    latest_replan = history[-1][3]
    latest_counts: np.ndarray | None = None
    for start, end, weights, replan_seq, counts, planned_length in history:
        length = end - start
        if length <= 0:
            raise ValueError("empty plan segment in history")
        if planned_length < length:
            raise RuntimeError("planned_length cannot be shorter than the segment")
        # Regenerate the permutation with the SAME length originally used,
        # then take the slice that survives in this epoch. This is what makes
        # a segment truncated by a later replan exactly reproducible.
        ds_full, local_full, planned_counts = _plan_segment(
            base_seed, epoch, replan_seq, datasets, weights, planned_length
        )
        # The recorded counts describe the full planned segment.
        if tuple(int(c) for c in planned_counts) != tuple(counts):
            raise RuntimeError("checkpoint history is inconsistent with weights")
        ds_parts.append(ds_full[:length])
        local_parts.append(local_full[:length])
        # Latest segment is never truncated (it runs to the epoch end).
        latest_counts = planned_counts
    return GlobalOrder(
        datasets=datasets,
        counts=latest_counts if latest_counts is not None else np.empty(0, np.int64),
        ds_indices=np.concatenate(ds_parts).astype(np.int64, copy=False),
        local_indices=np.concatenate(local_parts).astype(np.int64, copy=False),
        weights=latest_weights,
        replan_seq=latest_replan,
        history=list(history),
    )
