"""On-disk shard layout and tile access.

A dataset is stored as fixed-size ``.npy`` shard files plus one JSON manifest.
The manifest maps every dataset-local sample index to ``(shard_id, offset)``,
so the loader never scans directories to find a tile.

Reader processes build their own :class:`ShardStore`; tile arrays are opened
with ``mmap_mode='r'`` and the mapping is cached per process.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

MANIFEST_NAME = "manifest.json"


def synthetic_pixel(local_idx: int, y: int, x: int, c: int) -> int:
    """Deterministic raw pixel value of a synthetic tile.

    Both the shard writer and the test harness derive expected pixels from
    this single function, so a tile's identity can be verified from its
    content alone.
    """
    return int((local_idx * 131 + y * 17 + x * 7 + c * 3 + 11) % 256)


def synthetic_label(local_idx: int) -> int:
    return int(local_idx % 10)


@dataclass(frozen=True)
class ShardInfo:
    shard_id: str
    path: str
    dataset_id: str
    start: int  # first dataset-local index in this shard
    count: int


class ShardStore:
    """Process-local, read-only view over a shard directory."""

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)
        with open(os.path.join(self.root, MANIFEST_NAME), "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.tile_size: int = int(manifest["tile_size"])
        self.shards: list[ShardInfo] = [ShardInfo(**s) for s in manifest["shards"]]
        self.dataset_sizes: dict[str, int] = {
            k: int(v["size"]) for k, v in manifest["datasets"].items()
        }
        self._by_id: dict[str, ShardInfo] = {s.shard_id: s for s in self.shards}
        # Per-dataset contiguous segment table for index -> (shard, offset).
        self._segments: dict[str, list[ShardInfo]] = {}
        for s in self.shards:
            self._segments.setdefault(s.dataset_id, []).append(s)
        for lst in self._segments.values():
            lst.sort(key=lambda s: s.start)
        self._mmap_cache: dict[str, np.ndarray] = {}
        self._label_cache: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ layout
    def locate(self, dataset_id: str, local_idx: int) -> tuple[str, int]:
        """Map a dataset-local index to (shard_id, offset inside shard)."""
        segs = self._segments[dataset_id]
        # Binary search on segment starts.
        lo, hi = 0, len(segs)
        while lo < hi:
            mid = (lo + hi) // 2
            if segs[mid].start <= local_idx:
                lo = mid + 1
            else:
                hi = mid
        seg = segs[lo - 1]
        if local_idx >= seg.start + seg.count:
            raise IndexError(
                f"local index {local_idx} not present for dataset {dataset_id!r}"
            )
        return seg.shard_id, local_idx - seg.start

    def dataset_specs(self) -> list:
        from .permute import DatasetSpec

        return [
            DatasetSpec(dataset_id=did, size=size)
            for did, size in sorted(self.dataset_sizes.items())
        ]

    # -------------------------------------------------------------------- reads
    def _tiles_mmap(self, shard_id: str) -> np.ndarray:
        m = self._mmap_cache.get(shard_id)
        if m is None:
            info = self._by_id[shard_id]
            m = np.load(os.path.join(self.root, info.path), mmap_mode="r")
            self._mmap_cache[shard_id] = m
        return m

    def _labels_mmap(self, shard_id: str) -> np.ndarray:
        m = self._label_cache.get(shard_id)
        if m is None:
            info = self._by_id[shard_id]
            label_path = os.path.join(
                self.root, os.path.dirname(info.path),
                os.path.basename(info.path).replace("tiles_", "labels_"),
            )
            m = np.load(label_path, mmap_mode="r")
            self._label_cache[shard_id] = m
        return m

    def read_tile(self, shard_id: str, offset: int) -> np.ndarray:
        return np.array(self._tiles_mmap(shard_id)[offset])  # copy out of mmap

    def read_tiles(self, shard_id: str, offsets: np.ndarray) -> np.ndarray:
        """Read several tiles from one shard in one mmap indexing operation."""
        return np.array(self._tiles_mmap(shard_id)[np.asarray(offsets, dtype=np.int64)])

    def read_labels(self, shard_id: str, offsets: np.ndarray) -> np.ndarray:
        return np.array(
            self._labels_mmap(shard_id)[np.asarray(offsets, dtype=np.int64)]
        )

    def num_shards(self) -> int:
        return len(self.shards)


def make_synthetic_shards(
    root: str,
    datasets: dict[str, int],
    *,
    tile_size: int = 16,
    shard_size: int = 64,
    base_seed: int = 0,
) -> ShardStore:
    """Create a synthetic shard directory for demos and tests.

    Parameters
    ----------
    datasets:
        Mapping ``dataset_id -> number of samples``.
    shard_size:
        Number of tiles per shard file (last shard of a dataset may be
        shorter).
    """
    del base_seed  # content is deterministic from sample identity already
    root = os.path.abspath(root)
    shard_dir = os.path.join(root, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    yy, xx, cc = np.meshgrid(
        np.arange(tile_size), np.arange(tile_size), np.arange(3), indexing="ij"
    )
    infos: list[ShardInfo] = []
    ds_meta: dict[str, dict[str, int]] = {}
    for dataset_id, total in sorted(datasets.items()):
        ds_meta[dataset_id] = {"size": int(total)}
        for start in range(0, total, shard_size):
            count = min(shard_size, total - start)
            shard_id = f"{dataset_id}-{start // shard_size:05d}"
            local = np.arange(start, start + count, dtype=np.int64)
            tiles = (
                local[:, None, None, None] * 131
                + yy[None] * 17
                + xx[None] * 7
                + cc[None] * 3
                + 11
            ) % 256
            tiles = tiles.astype(np.uint8)
            labels = (local % 10).astype(np.int64)
            tile_path = os.path.join(shard_dir, f"tiles_{shard_id}.npy")
            label_path = os.path.join(shard_dir, f"labels_{shard_id}.npy")
            np.save(tile_path, tiles)
            np.save(label_path, labels)
            infos.append(
                ShardInfo(
                    shard_id=shard_id,
                    path=os.path.relpath(tile_path, root),
                    dataset_id=dataset_id,
                    start=start,
                    count=count,
                )
            )
    manifest = {
        "tile_size": tile_size,
        "shard_size": shard_size,
        "datasets": ds_meta,
        "shards": [
            {
                "shard_id": s.shard_id,
                "path": s.path,
                "dataset_id": s.dataset_id,
                "start": s.start,
                "count": s.count,
            }
            for s in infos
        ],
    }
    with open(os.path.join(root, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return ShardStore(root)
