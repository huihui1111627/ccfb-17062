"""farmloader: deterministic, resumable, multi-node training data loading.

Design contract (see README.md for details):

* The global logical sample sequence of epoch ``e`` is a pure function of
  ``(base_seed, e, dataset mix weights)`` only. It does NOT depend on the
  number of nodes, the number of reader processes, process speed, crashes or
  recoveries.
* Physical read order is a separate scheduling layer. Logical blocks are
  shuffled for cross-shard mixing and re-sorted inside each block so that a
  shard is read sequentially; a reorder buffer restores logical order before
  any batch is handed to the training side.
* Checkpoints store only a logical cursor. Resuming with a different node
  count re-plans the remaining segments; the emitted sample stream is
  identical to an uninterrupted run.
"""

from .augment import AugmentConfig, apply_augment, augment_seed
from .cluster import Cluster, ClusterConfig
from .node import NodeConfig
from .permute import (
    apportion,
    build_global_order,
    build_remaining_order,
    GlobalOrder,
)
from .schedule import (
    BlockPlan,
    build_block_plan,
    node_ranges,
    shuffle_stats,
)
from .shards import ShardStore, make_synthetic_shards
from .metrics import MetricsCollector

__all__ = [
    "AugmentConfig",
    "apply_augment",
    "augment_seed",
    "Cluster",
    "ClusterConfig",
    "NodeConfig",
    "apportion",
    "build_global_order",
    "build_remaining_order",
    "GlobalOrder",
    "BlockPlan",
    "build_block_plan",
    "node_ranges",
    "shuffle_stats",
    "ShardStore",
    "make_synthetic_shards",
    "MetricsCollector",
]
