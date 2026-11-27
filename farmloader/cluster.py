"""Cluster-level orchestration: topology changes, checkpoints, weight changes.

A :class:`Cluster` owns the deterministic logical orders (pure functions of
seed + epoch), one :class:`Node` per simulated training machine, and merges
node streams back into the single global logical sequence. All topology
knowledge lives here; nodes themselves only know their own segment list.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .augment import AugmentConfig
from .metrics import MetricsCollector
from .node import Node, NodeConfig
from .permute import (
    DatasetSpec,
    GlobalOrder,
    build_global_order,
    build_remaining_order,
    rebuild_order,
)
from .schedule import BlockPlan, build_block_plan, shuffle_stats
from .shards import ShardStore


@dataclass
class ClusterConfig:
    base_seed: int
    shard_root: str
    block_size: int = 32
    policy: str = "distribute"  # distribute | drop | pad
    batch_size: int = 8
    read_latency_ms: float = 0.0
    read_jitter_ms: float = 0.0
    lease_timeout_s: float = 10.0
    heartbeat_timeout_s: float = 8.0
    augment: AugmentConfig | None = None


@dataclass
class Topology:
    num_nodes: int
    workers_per_node: int


class Cluster:
    def __init__(
        self,
        config: ClusterConfig,
        *,
        topology: Topology,
        weights: tuple[float, ...] | list[float] | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.config = config
        self.metrics = metrics or MetricsCollector()
        self.store = ShardStore(config.shard_root)
        self.datasets: list[DatasetSpec] = self.store.dataset_specs()
        self._weights = tuple(
            float(w)
            for w in (
                weights
                if weights is not None
                else [float(s.size) for s in self.datasets]
            )
        )
        if len(self._weights) != len(self.datasets):
            raise ValueError("one weight per dataset is required")
        self._topology = topology
        self._nodes: dict[int, Node] = {}
        self._lock = threading.RLock()
        # Mutable per-epoch state.
        self._epoch: int | None = None
        self._order: GlobalOrder | None = None
        self._plan: BlockPlan | None = None
        self._cursor = 0  # next logical position to deliver
        self._epoch_active = False
        self._generation = 0  # bumped on every plan (re)build
        self._stats_cache: dict[int, dict] = {}
        self._build_nodes(topology)

    # ============================================================== lifecycle
    def _build_nodes(self, topology: Topology) -> None:
        for node in self._nodes.values():
            node.shutdown()
        self._nodes.clear()
        for node_id in range(topology.num_nodes):
            self._nodes[node_id] = Node(
                config=NodeConfig(
                    node_id=node_id,
                    workers_per_node=topology.workers_per_node,
                    read_latency_ms=self.config.read_latency_ms,
                    read_jitter_ms=self.config.read_jitter_ms,
                    lease_timeout_s=self.config.lease_timeout_s,
                    heartbeat_timeout_s=self.config.heartbeat_timeout_s,
                ),
                shard_root=self.config.shard_root,
                store=self.store,
                base_seed=self.config.base_seed,
                augment_config=self.config.augment,
                metrics=self.metrics,
            )

    def close(self) -> None:
        for node in self._nodes.values():
            node.shutdown()
        self._nodes.clear()

    def __enter__(self) -> "Cluster":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ============================================================== topology
    @property
    def topology(self) -> Topology:
        return self._topology

    def set_topology(self, topology: Topology) -> None:
        """Change node/worker counts.

        Outside an epoch this takes effect immediately. Mid-epoch it is
        rejected: call :meth:`checkpoint` first, then :meth:`resume` with the
        new topology so the remaining segments get re-planned (property 4).
        """
        with self._lock:
            if self._epoch_active:
                raise RuntimeError(
                    "topology cannot change mid-epoch without a checkpoint; "
                    "use checkpoint() + resume(topology=...)"
                )
            self._topology = topology
            self._build_nodes(topology)
            self.metrics.record_cluster_event(
                "topology",
                {
                    "num_nodes": topology.num_nodes,
                    "workers_per_node": topology.workers_per_node,
                },
            )

    # ============================================================== epochs
    def start_epoch(self, epoch: int) -> None:
        with self._lock:
            order = build_global_order(
                self.config.base_seed,
                epoch,
                self.datasets,
                self._weights,
            )
            self._launch_epoch(epoch, order, cursor=0)

    def _launch_epoch(self, epoch: int, order: GlobalOrder, *, cursor: int) -> None:
        self._generation += 1
        plan = build_block_plan(
            order,
            self.store,
            block_size=self.config.block_size,
            num_nodes=self._topology.num_nodes,
            base_seed=self.config.base_seed,
            epoch=epoch,
            policy=self.config.policy,
            workers_per_node=self._topology.workers_per_node,
            generation=self._generation,
            trim_from=cursor,
        )
        self._epoch = epoch
        self._order = order
        self._plan = plan
        self._cursor = cursor
        self._epoch_active = True
        self.metrics.record_shuffle_stats(
            epoch, shuffle_stats(order, self.store, plan).to_dict()
        )
        self.metrics.record_epoch_start(
            epoch,
            total=len(order),
            num_nodes=self._topology.num_nodes,
            workers_per_node=self._topology.workers_per_node,
            block_size=self.config.block_size,
            policy=self.config.policy,
            weights=order.weights,
            dataset_ids=[d.dataset_id for d in self.datasets],
            dataset_sizes=[d.size for d in self.datasets],
        )
        for node in self._nodes.values():
            node.start_epoch(plan, epoch)

    def finish_epoch(self) -> None:
        with self._lock:
            if not self._epoch_active:
                return
            dropped = len(self._plan.dropped_positions)
            padded = sum(a.pad_count for a in self._plan.node_assignments)
            self.metrics.record_epoch_end(self._epoch, dropped=dropped, padded=padded)
            self._stats_cache[self._epoch] = shuffle_stats(
                self._order, self.store, self._plan
            ).to_dict()
            self._epoch_active = False

    # ============================================================== weights
    def set_weights(
        self,
        weights: tuple[float, ...] | list[float],
        *,
        immediate: bool = False,
    ) -> None:
        """Change dataset mix weights.

        immediate=False (default): applies at the next epoch boundary, so the
        current epoch stays exactly reproducible.
        immediate=True: replans the unconsumed suffix of the current epoch;
        the already-emitted prefix is untouched and the new weights take
        effect on every later sample.
        """
        weights = tuple(float(w) for w in weights)
        if len(weights) != len(self.datasets):
            raise ValueError("one weight per dataset is required")
        with self._lock:
            old = self._weights
            self.metrics.record_weight_change(old, weights, immediate)
            if not immediate or not self._epoch_active:
                self._weights = weights
                return
            # Immediate mid-epoch replan.
            consumed = self._cursor
            new_order = build_remaining_order(
                self.config.base_seed,
                self._epoch,
                self._order,
                weights,
                consumed,
            )
            self._weights = weights
            # Re-plan only the suffix; nodes restart from the new plan.
            self._generation += 1
            plan = build_block_plan(
                new_order,
                self.store,
                block_size=self.config.block_size,
                num_nodes=self._topology.num_nodes,
                base_seed=self.config.base_seed,
                epoch=self._epoch,
                policy=self.config.policy,
                workers_per_node=self._topology.workers_per_node,
                generation=self._generation,
                trim_from=consumed,
            )
            self._order = new_order
            self._plan = plan
            for node in self._nodes.values():
                node.start_epoch(plan, self._epoch)
            self.metrics.record_cluster_event(
                "replan",
                {"epoch": self._epoch, "cursor": consumed, "weights": list(weights)},
            )

    # ============================================================== checkpoint
    def checkpoint(self, path: str) -> dict:
        """Persist everything needed to resume the run on any topology."""
        with self._lock:
            payload = {
                "version": 1,
                "base_seed": self.config.base_seed,
                "epoch": self._epoch,
                "cursor": self._cursor,
                "epoch_active": self._epoch_active,
                "weights": list(self._weights),
                "block_size": self.config.block_size,
                "policy": self.config.policy,
                "batch_size": self.config.batch_size,
                "order_history": self._order.history if self._order else None,
                "topology": {
                    "num_nodes": self._topology.num_nodes,
                    "workers_per_node": self._topology.workers_per_node,
                },
            }
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            self.metrics.record_checkpoint(path, payload)
            return payload

    def resume(
        self,
        path: str,
        *,
        topology: Topology | None = None,
        weights: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        """Restore from a checkpoint, optionally on a different topology."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        with self._lock:
            if topology is not None:
                self._topology = topology
                self._build_nodes(topology)
            if weights is not None:
                self._weights = tuple(float(w) for w in weights)
            else:
                self._weights = tuple(float(w) for w in payload["weights"])
            epoch = int(payload["epoch"])
            cursor = int(payload["cursor"])
            order = rebuild_order(
                self.config.base_seed,
                epoch,
                self.datasets,
                [tuple(h) for h in payload["order_history"]],
            )
            self._launch_epoch(epoch, order, cursor=cursor)
            self.metrics.record_cluster_event(
                "resume",
                {
                    "epoch": epoch,
                    "cursor": cursor,
                    "num_nodes": self._topology.num_nodes,
                },
            )

    # ============================================================== iteration
    def _owner_node(self, pos: int) -> int:
        for a in self._plan.node_assignments:
            if a.start <= pos < a.end:
                return a.node_id
        raise IndexError(pos)

    def iter_batches(self) -> Iterator[dict]:
        """Yield deterministic batches in global logical order.

        Each batch is a dict with arrays plus ``positions`` (logical positions)
        and a ``padded`` flag for synthetic entries.
        """
        if not self._epoch_active:
            raise RuntimeError("call start_epoch()/resume() before iter_batches()")
        batch_size = self.config.batch_size
        total_span = self._plan.total_span()

        pos = self._cursor
        batch_positions: list[int] = []
        tiles: list[np.ndarray] = []
        labels: list[int] = []
        uids: list[str] = []
        padded_flags: list[bool] = []

        def flush() -> dict:
            nonlocal batch_positions, tiles, labels, uids, padded_flags
            out = {
                "epoch": self._epoch,
                "positions": list(batch_positions),
                "tiles": np.stack(tiles, axis=0),
                "labels": np.array(labels, dtype=np.int64),
                "uids": list(uids),
                "padded": list(padded_flags),
            }
            self.metrics.record_batch(self._epoch, -1, batch_positions)
            batch_positions = []
            tiles = []
            labels = []
            uids = []
            padded_flags = []
            return out

        dropped_set = set(self._plan.dropped_positions)

        while pos < total_span:
            if pos in dropped_set:
                # 'drop' policy: this position is intentionally unused.
                pos += 1
                self._cursor = pos
                continue
            if self._plan.is_padding(pos):
                # Synthetic padding entry under the "pad" policy.
                entry = (
                    pos,
                    0,
                    -1,
                    "PAD",
                    -1,
                    np.zeros(
                        (self.store.tile_size, self.store.tile_size, 3),
                        dtype=np.uint8,
                    ),
                    -1,
                )
                is_pad = True
                uid = "PAD"
            else:
                node_id = self._owner_node(pos)
                entry = self._nodes[node_id].next_sample(timeout_s=60.0)
                if entry is None:
                    raise RuntimeError(
                        f"node {node_id} returned no sample for position {pos}"
                    )
                if entry[0] != pos:
                    raise RuntimeError(
                        f"ordering violation: wanted {pos}, got {entry[0]}"
                    )
                is_pad = False
                uid = self._order.uid(pos)
            batch_positions.append(pos)
            tiles.append(entry[5])
            labels.append(entry[6])
            uids.append(uid)
            padded_flags.append(is_pad)
            pos += 1
            self._cursor = pos
            if len(batch_positions) >= batch_size:
                yield flush()
        if batch_positions:
            yield flush()
        self.finish_epoch()

    # ============================================================== introspection
    def shuffle_stats(self, epoch: int | None = None) -> dict:
        if epoch is None:
            epoch = self._epoch
        if epoch in self._stats_cache:
            return self._stats_cache[epoch]
        if self._plan is not None and epoch == self._epoch:
            return shuffle_stats(self._order, self.store, self._plan).to_dict()
        # Recompute for an arbitrary past epoch from scratch (deterministic).
        order = build_global_order(
            self.config.base_seed, epoch, self.datasets, self._weights
        )
        plan = build_block_plan(
            order,
            self.store,
            block_size=self.config.block_size,
            num_nodes=self._topology.num_nodes,
            base_seed=self.config.base_seed,
            epoch=epoch,
            policy=self.config.policy,
            workers_per_node=self._topology.workers_per_node,
        )
        return shuffle_stats(order, self.store, plan).to_dict()

    def node_progress(self) -> list[dict]:
        return [node.progress() for node in self._nodes.values()]

    def current_plan(self) -> BlockPlan | None:
        return self._plan

    def current_order(self) -> GlobalOrder | None:
        return self._order

    @property
    def cursor(self) -> int:
        return self._cursor
