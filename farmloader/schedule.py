"""Physical scheduling: block shuffle, node/worker assignment, shuffle stats.

Two layers meet here:

* :mod:`farmloader.permute` produces the logical order (what training sees).
* This module turns it into *segments* — shard-sorted chunks of work assigned
  to nodes and reader processes — while keeping every entry tagged with its
  logical position, so a reorder buffer can always restore logical order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .permute import GlobalOrder
from .seeds import block_rng
from .shards import ShardStore

REMAINDER_POLICIES = ("distribute", "drop", "pad")


@dataclass(frozen=True)
class PhysicalEntry:
    """One tile to read, tagged with its position in the logical order."""

    logical_pos: int
    ds_index: int
    local_idx: int
    shard_id: str
    offset: int


@dataclass
class Segment:
    """Unit of work handed to one reader process.

    Entries are stored in *physical* order (sorted by shard then offset) so a
    worker reads each shard sequentially.
    """

    segment_id: str
    node_id: int
    worker_id: int
    logical_start: int
    logical_end: int  # exclusive
    block_index: int
    entries: list[PhysicalEntry]
    dataset_ids: list[str] = field(default_factory=list)  # ds_index -> id

    def __len__(self) -> int:
        return len(self.entries)


@dataclass
class NodeAssignment:
    node_id: int
    start: int  # logical positions owned, inclusive / exclusive
    end: int
    pad_count: int = 0  # synthetic padding entries ("pad" policy only)


@dataclass
class BlockPlan:
    epoch: int
    block_size: int
    total_length: int
    policy: str
    node_assignments: list[NodeAssignment]
    segments: list[Segment]
    generation: int = 0  # unique per (re)build; distinguishes same-epoch replans
    dropped_positions: list[int] = field(default_factory=list)
    block_physical_order: list[int] = field(default_factory=list)
    # Per-block physical shard sequence, used by the dashboard.
    block_shard_sequences: dict[int, list[str]] = field(default_factory=dict)

    def segments_for_node(self, node_id: int) -> list[Segment]:
        return [s for s in self.segments if s.node_id == node_id]

    def total_span(self) -> int:
        """One past the highest logical slot any node may emit.

        Real samples occupy up to ``total_length``; under the 'pad' policy the
        last node may emit additional synthetic slots after its real range.
        Computed as ``max(start) + max(cap)`` is wrong once assignments are
        offset on resume, so derive it from real length plus total padding.
        """
        if not self.node_assignments:
            return self.total_length
        if self.policy == "pad":
            return self.total_length + sum(
                a.pad_count for a in self.node_assignments
            )
        return self.total_length

    def is_padding(self, logical_pos: int) -> bool:
        """True for synthetic padding slots under the 'pad' policy."""
        if self.policy != "pad":
            return False
        for a in self.node_assignments:
            cap = (a.end - a.start) + a.pad_count
            if a.start <= logical_pos < a.start + cap and logical_pos >= a.end:
                return True
        return False

    def owner_node(self, logical_pos: int) -> int:
        for a in self.node_assignments:
            if a.start <= logical_pos < a.end:
                return a.node_id
        raise IndexError(f"position {logical_pos} is not assigned to any node")


# ---------------------------------------------------------------- node ranges
def node_ranges(
    total: int, num_nodes: int, policy: str = "distribute"
) -> tuple[list[NodeAssignment], list[int]]:
    """Split logical positions ``[0, total)`` across nodes.

    Policies
    --------
    distribute:
        Every real sample is owned by exactly one node; node sizes differ by
        at most one, larger nodes first. Default.
    drop:
        Only ``floor(total / n) * n`` samples are used; the trailing
        ``total mod n`` positions are returned as dropped and never read.
    pad:
        Every node receives ``ceil(total / n)`` slots; nodes that run out of
        real samples get explicit padding entries (marked, never confused
        with real data).
    """
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")
    if policy not in REMAINDER_POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {REMAINDER_POLICIES}")

    base, rem = divmod(total, num_nodes)
    assignments: list[NodeAssignment] = []
    dropped: list[int] = []

    if policy == "distribute":
        for node in range(num_nodes):
            start = node * base + min(node, rem)
            size = base + (1 if node < rem else 0)
            assignments.append(NodeAssignment(node, start, start + size))
    elif policy == "drop":
        used = base * num_nodes
        for node in range(num_nodes):
            assignments.append(
                NodeAssignment(node, node * base, (node + 1) * base)
            )
        dropped = list(range(used, total))
    else:  # pad
        cap = math.ceil(total / num_nodes)
        for node in range(num_nodes):
            start = node * cap
            real_end = min(start + cap, total)
            if start >= total:
                assignments.append(NodeAssignment(node, total, total, cap))
            else:
                assignments.append(
                    NodeAssignment(node, start, real_end, cap - (real_end - start))
                )
    return assignments, dropped


# ------------------------------------------------------------------ block plan
def build_block_plan(
    order: GlobalOrder,
    store: ShardStore,
    *,
    block_size: int,
    num_nodes: int,
    base_seed: int,
    epoch: int,
    policy: str = "distribute",
    workers_per_node: int = 1,
    generation: int = 0,
    trim_from: int = 0,
) -> BlockPlan:
    """Turn a logical order into node/worker-assigned, shard-sorted segments.

    ``trim_from`` drops every entry (and any segment left empty) whose
    logical position is below it. It is used on checkpoint resume so nodes
    only schedule the still-unconsumed suffix while keeping their global
    logical positions unchanged.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if workers_per_node <= 0:
        raise ValueError("workers_per_node must be positive")

    total = len(order)
    # On resume the node split applies to the remaining suffix only, then is
    # offset back into global logical positions. This is what makes the
    # post-resume sample stream identical to an uninterrupted run while
    # allowing a different node count (design property 4).
    effective_total = total - trim_from
    rel_assignments, rel_dropped = node_ranges(effective_total, num_nodes, policy)
    assignments = [
        NodeAssignment(
            node_id=a.node_id,
            start=a.start + trim_from,
            end=a.end + trim_from,
            pad_count=a.pad_count,
        )
        for a in rel_assignments
    ]
    dropped = [p + trim_from for p in rel_dropped]
    owner = np.full(total, -1, dtype=np.int64)
    for a in assignments:
        if a.end > a.start:
            owner[a.start:a.end] = a.node_id

    # Logical blocks (contiguous chunks of the logical order).
    num_blocks = math.ceil(total / block_size)
    rng = block_rng(base_seed, epoch)
    physical_block_order = list(int(b) for b in rng.permutation(num_blocks))

    segments: list[Segment] = []
    block_shard_sequences: dict[int, list[str]] = {}

    for block_index in physical_block_order:
        b_start = block_index * block_size
        b_end = min(b_start + block_size, total)
        entries: list[PhysicalEntry] = []
        for pos in range(b_start, b_end):
            ds_index = int(order.ds_indices[pos])
            local_idx = int(order.local_indices[pos])
            dataset_id = order.datasets[ds_index].dataset_id
            shard_id, offset = store.locate(dataset_id, local_idx)
            entries.append(
                PhysicalEntry(pos, ds_index, local_idx, shard_id, offset)
            )
        # Resume: discard already-consumed positions from this block.
        if trim_from:
            entries = [e for e in entries if e.logical_pos >= trim_from]
            if not entries:
                continue
        # Physical order within the block: sequential per shard.
        entries.sort(key=lambda e: (e.shard_id, e.offset))
        block_shard_sequences[block_index] = [e.shard_id for e in entries]

        # Cut the block at node ownership boundaries; each piece is a segment.
        sub = 0
        run_start = 0
        run_node = owner[entries[0].logical_pos]
        for i in range(1, len(entries) + 1):
            if i == len(entries) or owner[entries[i].logical_pos] != run_node:
                piece = entries[run_start:i]
                logical_start = min(e.logical_pos for e in piece)
                logical_end = max(e.logical_pos for e in piece) + 1
                seg = Segment(
                    segment_id=f"g{generation}-e{epoch}-b{block_index:06d}-n{int(run_node)}-s{sub}",
                    node_id=int(run_node),
                    worker_id=-1,  # assigned below
                    logical_start=logical_start,
                    logical_end=logical_end,
                    block_index=block_index,
                    entries=piece,
                    dataset_ids=[d.dataset_id for d in order.datasets],
                )
                segments.append(seg)
                sub += 1
                if i < len(entries):
                    run_node = owner[entries[i].logical_pos]
                    run_start = i

    # Deterministic per-node worker assignment (round-robin over the node's
    # segments). Ordering guarantees come from the reorder buffer, not from
    # which worker happens to finish first.
    for node_id in range(num_nodes):
        node_segs = [s for s in segments if s.node_id == node_id]
        node_segs.sort(key=lambda s: (s.logical_start, s.segment_id))
        for i, seg in enumerate(node_segs):
            seg.worker_id = i % workers_per_node

    segments.sort(key=lambda s: (s.node_id, s.logical_start, s.segment_id))
    return BlockPlan(
        epoch=epoch,
        block_size=block_size,
        total_length=total,
        policy=policy,
        node_assignments=assignments,
        segments=segments,
        generation=generation,
        dropped_positions=dropped,
        block_physical_order=physical_block_order,
        block_shard_sequences=block_shard_sequences,
    )


# ---------------------------------------------------------------- shuffle stats
@dataclass
class ShuffleStats:
    block_size: int
    num_blocks: int
    # Logical order: how often consecutive samples switch shards (high = good
    # cross-shard mixing).
    logical_shard_switches: int
    logical_switch_ratio: float
    # Physical order: switches remaining after block-internal sorting (low =
    # mostly sequential shard reads).
    physical_shard_switches: int
    physical_switch_ratio: float
    mean_physical_shard_run: float
    # Spearman rank correlation between logical and physical sample position.
    spearman_logical_vs_physical: float

    def to_dict(self) -> dict:
        return {
            "block_size": self.block_size,
            "num_blocks": self.num_blocks,
            "logical_shard_switches": self.logical_shard_switches,
            "logical_switch_ratio": round(self.logical_switch_ratio, 6),
            "physical_shard_switches": self.physical_shard_switches,
            "physical_switch_ratio": round(self.physical_switch_ratio, 6),
            "mean_physical_shard_run": round(self.mean_physical_shard_run, 4),
            "spearman_logical_vs_physical": round(
                self.spearman_logical_vs_physical, 6
            ),
        }


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-rank implementation (same convention as scipy.stats.rankdata)."""
    a = np.asarray(a)
    sorter = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    sorted_a = a[sorter]
    i = 0
    n = a.size
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        ranks[sorter[i:j]] = (i + j - 1) / 2.0 + 1
        i = j
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 1.0
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx ** 2).sum() * (ry ** 2).sum()))
    if denom == 0.0:
        return 1.0
    return float((rx * ry).sum() / denom)


def shuffle_stats(order: GlobalOrder, store: ShardStore, plan: BlockPlan) -> ShuffleStats:
    """Quantify the shuffle/sequential-read trade-off of a block plan."""
    total = len(order)
    logical_shards = np.empty(total, dtype=object)
    for pos in range(total):
        ds_index = int(order.ds_indices[pos])
        dataset_id = order.datasets[ds_index].dataset_id
        shard_id, _ = store.locate(dataset_id, int(order.local_indices[pos]))
        logical_shards[pos] = shard_id

    logical_switches = int(np.sum(logical_shards[1:] != logical_shards[:-1]))

    physical_order: list[PhysicalEntry] = []
    for block_index in plan.block_physical_order:
        block_segs = [s for s in plan.segments if s.block_index == block_index]
        block_segs.sort(key=lambda s: s.segment_id)
        for seg in block_segs:
            physical_order.extend(seg.entries)

    phys_shards = np.array([e.shard_id for e in physical_order], dtype=object)
    phys_positions = np.array([e.logical_pos for e in physical_order], dtype=np.int64)
    physical_switches = int(np.sum(phys_shards[1:] != phys_shards[:-1]))

    # Mean run length of equal-shard sequences in physical order.
    if phys_shards.size:
        run_edges = np.concatenate(
            ([0], np.nonzero(phys_shards[1:] != phys_shards[:-1])[0] + 1,
             [phys_shards.size])
        )
        run_lengths = np.diff(run_edges)
        mean_run = float(run_lengths.mean())
    else:
        mean_run = 0.0

    # Physical position index of each logical position.
    phys_index_of = np.empty(total, dtype=np.int64)
    phys_index_of[phys_positions] = np.arange(phys_positions.size)
    spearman = _spearman(np.arange(total), phys_index_of)

    denom = max(total - 1, 1)
    return ShuffleStats(
        block_size=plan.block_size,
        num_blocks=len(plan.block_physical_order),
        logical_shard_switches=logical_switches,
        logical_switch_ratio=logical_switches / denom,
        physical_shard_switches=physical_switches,
        physical_switch_ratio=physical_switches / denom,
        mean_physical_shard_run=mean_run,
        spearman_logical_vs_physical=spearman,
    )
