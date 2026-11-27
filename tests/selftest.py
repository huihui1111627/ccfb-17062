"""farmloader self-test suite.

Run directly (no third-party test framework required):

    python -m tests.selftest

The suite is the acceptance gate described in the task: fixed-seed multi-epoch
runs with random topology changes, reader-process kills and checkpoint
restores, verifying

1. every sample appears exactly once per epoch (per configured policy);
2. the resumed/topology-changed stream matches an uninterrupted reference run
   position by position;
3. augmentation is pixel-identical regardless of node/worker placement;
4. weighted mixing meets its target proportions exactly.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter

import numpy as np

from farmloader.augment import AugmentConfig
from farmloader.cluster import Cluster, ClusterConfig, Topology
from farmloader.metrics import MetricsCollector
from farmloader.permute import (
    DatasetSpec,
    apportion,
    build_global_order,
)
from farmloader.schedule import build_block_plan, node_ranges, shuffle_stats
from farmloader.seeds import chaos_rng
from farmloader.shards import ShardStore, make_synthetic_shards
from farmloader.web.server import DashboardServer

from .reference import (
    expected_augmented_tile,
    expected_label,
    reference_order,
)

PASS = "PASS"
_failures: list[str] = []


def prop_weights(store: ShardStore) -> tuple[float, ...]:
    """Weights proportional to dataset sizes -> each epoch is a full-set permutation."""
    return tuple(float(s.size) for s in store.dataset_specs())


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"  ✓ {msg}")
    else:
        _failures.append(msg)
        print(f"  ✗ FAIL: {msg}")


# ============================================================ 1. pure logic
def test_apportion() -> None:
    print("[1a] apportion / largest remainder")
    counts = apportion(10, [1.0, 1.0, 1.0])
    check(list(counts) == [4, 3, 3], f"10 over 3 equal weights -> {counts}")
    check(int(counts.sum()) == 10, "counts sum to total exactly")

    counts = apportion(7, [3.0, 2.0, 2.0])
    check(int(counts.sum()) == 7, "weighted counts sum exactly")
    # raw: 3,2,2 -> exact; check a messy one
    counts = apportion(100, [1.0, 2.0, 3.0, 0.7])
    check(int(counts.sum()) == 100, "messy weights still sum exactly")
    check(list(apportion(5, [1.0, 1.0])) == [3, 2], "tie breaks toward low index")

    # Determinism across calls.
    again = apportion(100, [1.0, 2.0, 3.0, 0.7])
    check(np.array_equal(again, counts), "apportionment is deterministic")


def test_node_ranges_policies() -> None:
    print("[1b] node range remainder policies")
    a, dropped = node_ranges(10, 3, "distribute")
    sizes = [x.end - x.start for x in a]
    check(sizes == [4, 3, 3], f"distribute sizes {sizes}")
    check(dropped == [], "distribute drops nothing")
    check([x.pad_count for x in a] == [0, 0, 0], "distribute has no padding")

    a, dropped = node_ranges(10, 3, "drop")
    sizes = [x.end - x.start for x in a]
    check(sizes == [3, 3, 3], f"drop sizes {sizes}")
    check(dropped == [9], f"drop reports dropped positions {dropped}")

    a, dropped = node_ranges(10, 3, "pad")
    caps = [(x.end - x.start) + x.pad_count for x in a]
    check(caps == [4, 4, 4], f"pad equal caps {caps}")
    check(sum(x.pad_count for x in a) == 2, "pad adds total-n mod n markers")
    check(dropped == [], "pad drops nothing")

    # Contiguity / coverage.
    for policy in ("distribute", "drop", "pad"):
        assigns, _ = node_ranges(17, 4, policy)
        covered = sorted(
            p for x in assigns for p in range(x.start, x.end)
        )
        check(covered == list(range(min(17, len(covered)))), f"{policy}: ranges contiguous")


def test_logical_order_determinism() -> None:
    print("[1c] logical order independent of topology")
    base_seed = 20261128
    datasets = [DatasetSpec("A", 50), DatasetSpec("B", 70)]
    order1 = build_global_order(base_seed, 3, datasets, (1.0, 1.0))
    order2 = build_global_order(base_seed, 3, datasets, (1.0, 1.0))
    check(np.array_equal(order1.ds_indices, order2.ds_indices), "rebuild gives same ds order")
    check(np.array_equal(order1.local_indices, order2.local_indices),
          "rebuild gives same local order")

    # Matches the independent reference implementation.
    ref = reference_order(base_seed, 3, [50, 70], [1.0, 1.0])
    got = list(zip(order1.ds_indices.tolist(), order1.local_indices.tolist()))
    check(got == ref, "order matches independent reference implementation")

    # Different seed / epoch -> different order; same seed -> same across "nodes".
    order_other_epoch = build_global_order(base_seed, 4, datasets, (1.0, 1.0))
    check(not np.array_equal(order1.ds_indices, order_other_epoch.ds_indices),
          "different epoch changes the order")
    # Equal weights => equal slot counts; the small dataset is up-sampled and
    # the large one down-sampled by design. Verify each dataset's draw is a
    # valid permutation-with-repetition (no index outside its range).
    for d, spec in enumerate(datasets):
        loc = order1.local_indices[order1.ds_indices == d]
        check(int(loc.min()) >= 0 and int(loc.max()) < spec.size,
              f"dataset {d} draws stay inside its index range")
    # When weights are proportional to sizes, the epoch IS a true permutation.
    proportional = build_global_order(
        base_seed, 3, datasets, tuple(float(s.size) for s in datasets))
    pairs = set(zip(proportional.ds_indices.tolist(),
                    proportional.local_indices.tolist()))
    expected_pairs = set(
        (d, i) for d in range(len(datasets))
        for i in range(datasets[d].size)
    )
    check(pairs == expected_pairs,
          "size-proportional weights give a true full-set permutation")
    check(len(pairs) == len(proportional), "proportional epoch has no duplicates")


def test_block_plan_topology_invariance(store: ShardStore, base_seed: int) -> None:
    print("[1d] physical plan: topology only changes ownership, not sequences")
    datasets = store.dataset_specs()
    order = build_global_order(base_seed, 0, datasets, tuple(1.0 for _ in datasets))
    plan8 = build_block_plan(order, store, block_size=16, num_nodes=8,
                             base_seed=base_seed, epoch=0, workers_per_node=2)
    plan12 = build_block_plan(order, store, block_size=16, num_nodes=12,
                              base_seed=base_seed, epoch=0, workers_per_node=3)
    seq8 = sorted((e.logical_pos, e.shard_id, e.offset)
                  for s in plan8.segments for e in s.entries)
    seq12 = sorted((e.logical_pos, e.shard_id, e.offset)
                   for s in plan12.segments for e in s.entries)
    check(seq8 == seq12, "physical entry sequence identical for 8 vs 12 nodes")
    check(plan8.block_physical_order == plan12.block_physical_order,
          "block shuffle independent of node/worker counts")

    # Every owned logical position appears exactly once.
    owned = [e.logical_pos for s in plan8.segments for e in s.entries]
    check(sorted(owned) == list(range(len(order) - len(plan8.dropped_positions))),
          "every non-dropped position scheduled exactly once")

    # Within a segment, shards are read sequentially.
    for seg in plan8.segments:
        keys = [(e.shard_id, e.offset) for e in seg.entries]
        check(keys == sorted(keys), f"segment {seg.segment_id} is shard-sorted")


def test_shuffle_stats_tradeoff(store: ShardStore, base_seed: int) -> None:
    print("[1e] shuffle statistics respond to block_size")
    datasets = store.dataset_specs()
    order = build_global_order(base_seed, 1, datasets, tuple(1.0 for _ in datasets))
    small = shuffle_stats(
        order, store,
        build_block_plan(order, store, block_size=4, num_nodes=4,
                         base_seed=base_seed, epoch=1))
    large = shuffle_stats(
        order, store,
        build_block_plan(order, store, block_size=128, num_nodes=4,
                         base_seed=base_seed, epoch=1))
    check(large.physical_switch_ratio <= small.physical_switch_ratio,
          f"larger block lowers physical shard switches "
          f"({large.physical_switch_ratio:.3f} <= {small.physical_switch_ratio:.3f})")
    check(large.mean_physical_shard_run >= small.mean_physical_shard_run,
          "larger block lengthens sequential shard runs")
    check(-1.0 <= small.spearman_logical_vs_physical <= 1.0,
          "spearman within [-1, 1]")


# ============================================================ 2. cluster runs
def _drain(cluster: Cluster) -> list[dict]:
    return list(cluster.iter_batches())


def test_basic_epoch_permutation(store: ShardStore, tmpdir: str,
                                 base_seed: int, aug: AugmentConfig) -> None:
    print("[2a] single-node run: exact permutation + pixel-exact augmentation")
    metrics = MetricsCollector()
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=16, batch_size=8, augment=aug)
    with Cluster(cfg, topology=Topology(1, 3), metrics=metrics) as cluster:
        cluster.start_epoch(0)
        batches = _drain(cluster)

    positions = [p for b in batches for p in b["positions"]]
    check(positions == list(range(len(positions))), "batches emitted in strict logical order")
    uids = [u for b in batches for u in b["uids"]]
    check(len(uids) == len(set(uids)), "every sample uid appears exactly once")
    check(len(uids) == sum(d.size for d in store.dataset_specs()),
          "epoch covers the full sample set")

    # Pixel-exact augmentation against independent expected output.
    order = build_global_order(base_seed, 0, store.dataset_specs(),
                               prop_weights(store))
    ok_px, ok_label = True, True
    for b in batches:
        for i, pos in enumerate(b["positions"]):
            did = order.dataset_id(pos)
            local = order.local_idx(pos)
            expected = expected_augmented_tile(
                base_seed, 0, did, local, store.tile_size, aug)
            if not np.array_equal(expected, b["tiles"][i]):
                ok_px = False
            if int(b["labels"][i]) != expected_label(local):
                ok_label = False
    check(ok_px, "every augmented tile pixel-identical to independent reference")
    check(ok_label, "labels match sample identity")
    dist = metrics.read_distribution(0)
    check(set(dist["logical"].keys()) == {"1"}, f"logical read counts all == 1: {dist['logical']}")


def test_topology_independence(store: ShardStore, tmpdir: str,
                               base_seed: int, aug: AugmentConfig) -> None:
    print("[2b] same sequence across 1/3/8 nodes and 1/2/4 workers")
    reference_uids, reference_tiles = None, None
    for num_nodes, workers in [(1, 1), (3, 2), (8, 4), (5, 3)]:
        cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                            block_size=16, batch_size=8, augment=aug)
        with Cluster(cfg, topology=Topology(num_nodes, workers)) as cluster:
            cluster.start_epoch(2)
            batches = _drain(cluster)
        uids = [u for b in batches for u in b["uids"]]
        tiles = np.concatenate([b["tiles"] for b in batches], axis=0)
        if reference_uids is None:
            reference_uids, reference_tiles = uids, tiles
        check(uids == reference_uids, f"topology {num_nodes}x{workers}: uid sequence identical")
        check(np.array_equal(tiles, reference_tiles),
              f"topology {num_nodes}x{workers}: augmented pixels identical")


def test_remainder_policies(store: ShardStore, base_seed: int) -> None:
    print("[2c] remainder policies distribute/drop/pad through a full cluster")
    for policy in ("distribute", "drop", "pad"):
        cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                            block_size=11, batch_size=7, policy=policy)
        with Cluster(cfg, topology=Topology(3, 2)) as cluster:
            cluster.start_epoch(0)
            batches = _drain(cluster)
        real_uids = [u for b in batches for u in b["uids"] if u != "PAD"]
        padded = sum(sum(b["padded"]) for b in batches)
        check(len(real_uids) == len(set(real_uids)),
              f"{policy}: real samples unique")
        total = sum(d.size for d in store.dataset_specs())
        if policy == "distribute":
            check(len(real_uids) == total, f"{policy}: full set delivered")
            check(padded == 0, f"{policy}: no padding")
        elif policy == "drop":
            check(len(real_uids) == total - (total % 3), f"{policy}: remainder dropped")
        else:
            check(len(real_uids) == total, f"{policy}: all real samples present")
            check(padded == (-total) % 3, f"{policy}: correct number of pad markers")


# ============================================================ 3. crash safety
def test_reader_crash_invariance(store: ShardStore, base_seed: int,
                                 aug: AugmentConfig) -> None:
    print("[3a] reader crashes: stream content/order unchanged, only slower")
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=12, batch_size=8, augment=aug,
                        read_latency_ms=0.2, lease_timeout_s=5.0,
                        heartbeat_timeout_s=4.0)
    with Cluster(cfg, topology=Topology(2, 3)) as clean:
        clean.start_epoch(0)
        ref_batches = _drain(clean)
    ref_uids = [u for b in ref_batches for u in b["uids"]]
    ref_tiles = np.concatenate([b["tiles"] for b in ref_batches], axis=0)

    with Cluster(cfg, topology=Topology(2, 3)) as crashed:
        crashed.start_epoch(0)
        rng = chaos_rng(base_seed + 1)
        # Arm several mid-segment crashes plus hard kills while draining.
        for node in crashed._nodes.values():
            node.crash_worker_next_segment(0, crash_after=2)
        kill_t = threading.Timer(0.4, lambda: [
            n.hard_kill_worker(int(rng.integers(0, 3)))
            for n in list(crashed._nodes.values())
        ])
        kill_t.start()
        try:
            bad_batches = _drain(crashed)
        finally:
            kill_t.cancel()
    bad_uids = [u for b in bad_batches for u in b["uids"]]
    bad_tiles = np.concatenate([b["tiles"] for b in bad_batches], axis=0)
    check(bad_uids == ref_uids, "crashed run: uid sequence identical to clean run")
    check(np.array_equal(bad_tiles, ref_tiles), "crashed run: pixels identical")
    check(len(bad_uids) == len(set(bad_uids)), "crashed run: no duplicated samples")
    retried = [s for s in crashed.metrics.snapshot()["segments"] if s["retried"]]
    check(len(retried) > 0, f"crashes really happened: {len(retried)} retried segments")
    # Hard kills / os._exit happen before the worker replies, so the failed
    # attempt's reads never reach the collector; the whole segment is simply
    # re-read. Physical counts therefore stay at 1, which proves the retry
    # never double-delivers. (Stale-result dedup is covered separately.)
    physical = crashed.metrics.read_distribution(0)["physical"]
    check(set(physical.keys()) == {"1"},
          f"pre-reply crash -> clean re-read, physical counts all 1: {physical}")
    logical = crashed.metrics.read_distribution(0)["logical"]
    check(set(logical.keys()) == {"1"}, "logical delivery still exactly once each")
    crash_events = crashed.metrics.crashes
    check(len(crash_events) > 0, f"crash/restart events recorded: {len(crash_events)}")


def test_stale_result_is_discarded(store: ShardStore, base_seed: int) -> None:
    print("[3c] stale/zombie results carrying an old attempt number are dropped")
    from farmloader.node import _TASK_DONE

    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=12, batch_size=8)
    with Cluster(cfg, topology=Topology(1, 2)) as cluster:
        cluster.start_epoch(0)
        node = cluster._nodes[0]
        # Let the first segment get dispatched, then forge a stale result for a
        # segment that is about to be retried under a higher attempt number.
        deadline = time.time() + 10
        while not node._inflight and time.time() < deadline:
            time.sleep(0.01)
        check(len(node._inflight) > 0, "a segment was dispatched")
        seg_id = next(iter(node._inflight))
        ps = node._inflight[seg_id]
        old_attempt = ps.attempt
        # Simulate an attempt-1 zombie replying after the supervisor has moved
        # the segment to attempt 2.
        ps.attempt = old_attempt + 1
        if ps.inflight is not None:
            ps.inflight.attempt = old_attempt + 1
        fake_entry = (
            ps.segment.entries[0].logical_pos,
            ps.segment.entries[0].ds_index,
            ps.segment.entries[0].local_idx,
            ps.segment.entries[0].shard_id,
            ps.segment.entries[0].offset,
            np.zeros((store.tile_size, store.tile_size, 3), np.uint8),
            0,
        )
        node.pool.result_queue.put(
            (_TASK_DONE, seg_id, old_attempt, node.node_id, 0, [fake_entry])
        )
        node._pump_results()
        check(fake_entry[0] not in node._buffer,
              "stale-attempt result did not enter the reorder buffer")
        # The real run still completes as a clean full-set permutation.
        batches = _drain(cluster)
    uids = [u for b in batches for u in b["uids"]]
    check(len(uids) == len(set(uids)), "no duplicates despite forged zombie result")
    check(len(uids) == sum(d.size for d in store.dataset_specs()),
          "full set still delivered exactly once")


def test_worker_speed_independence(store: ShardStore, base_seed: int) -> None:
    print("[3b] uneven worker speeds do not change batch order")
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=10, batch_size=8,
                        read_latency_ms=0.5, read_jitter_ms=4.0)
    with Cluster(cfg, topology=Topology(3, 4)) as cluster:
        cluster.start_epoch(1)
        batches = _drain(cluster)
    positions = [p for b in batches for p in b["positions"]]
    check(positions == list(range(len(positions))),
          "jittery workers still emit strictly ordered positions")


# ============================================================ 4. checkpoint
def test_checkpoint_topology_change(store: ShardStore, base_seed: int,
                                    aug: AugmentConfig, tmpdir: str) -> None:
    print("[4a] mid-epoch checkpoint + resume on different node count")
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=13, batch_size=8, augment=aug,
                        read_latency_ms=0.1)
    # Uninterrupted reference.
    with Cluster(cfg, topology=Topology(4, 2)) as ref:
        ref.start_epoch(0)
        ref_batches = _drain(ref)
    ref_uids = [u for b in ref_batches for u in b["uids"]]
    ref_tiles = np.concatenate([b["tiles"] for b in ref_batches], axis=0)

    # Interrupted run: consume roughly half, checkpoint, resume on 7 nodes.
    with Cluster(cfg, topology=Topology(4, 2)) as runner:
        runner.start_epoch(0)
        seen: list[dict] = []
        target = len(ref_uids) // 2
        for batch in runner.iter_batches():
            seen.append(batch)
            if runner.cursor >= target:
                break
        ckpt = os.path.join(tmpdir, "ckpt-half.json")
        runner.checkpoint(ckpt)
        before_cursor = runner.cursor

    with Cluster(cfg, topology=Topology(7, 3)) as runner2:
        runner2.resume(ckpt)
        check(runner2.cursor == before_cursor, "resume restores exact cursor")
        rest = _drain(runner2)

    all_uids = [u for b in seen for u in b["uids"]] + \
               [u for b in rest for u in b["uids"]]
    all_tiles = np.concatenate(
        [np.concatenate([b["tiles"] for b in seen], axis=0)] +
        [b["tiles"] for b in rest], axis=0)
    check(all_uids == ref_uids, "resume sequence matches uninterrupted reference")
    check(np.array_equal(all_tiles, ref_tiles), "resume pixels match reference")
    check(len(all_uids) == len(set(all_uids)), "resume introduces no duplicates/gaps")

    # Resume on yet another topology (2 nodes, 5 workers) from a second point.
    with Cluster(cfg, topology=Topology(4, 2)) as runner3:
        runner3.start_epoch(0)
        seen3 = []
        for batch in runner3.iter_batches():
            seen3.append(batch)
            if runner3.cursor >= len(ref_uids) // 3:
                break
        ckpt2 = os.path.join(tmpdir, "ckpt-third.json")
        runner3.checkpoint(ckpt2)
    with Cluster(cfg, topology=Topology(2, 5)) as runner4:
        runner4.resume(ckpt2)
        rest4 = _drain(runner4)
    uids4 = [u for b in seen3 for u in b["uids"]] + \
            [u for b in rest4 for u in b["uids"]]
    check(uids4 == ref_uids, "second resume (2x5) also matches reference")


def test_checkpoint_restart_process(store: ShardStore, base_seed: int,
                                    tmpdir: str) -> None:
    print("[4b] checkpoint file rebuilds order via history only")
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=9, batch_size=8)
    with Cluster(cfg, topology=Topology(3, 2)) as c1:
        c1.start_epoch(5)
        for batch in c1.iter_batches():
            if c1.cursor >= 23:
                break
        expected_cursor = c1.cursor  # batch boundary, >= 23
        path = os.path.join(tmpdir, "fresh-process.json")
        payload = c1.checkpoint(path)
    # Simulate a brand-new process: only the JSON file survives. The on-disk
    # content must parse back to the same logical payload (the checkpoint
    # itself contains no wall-clock fields).
    with open(path) as f:
        payload2 = json.load(f)
    # JSON turns tuples into lists; compare on the round-tripped structure.
    check(json.loads(json.dumps(payload)) == payload2,
          "checkpoint content is stable, timestamp-free JSON")
    with Cluster(cfg, topology=Topology(6, 2)) as c2:
        c2.resume(path)
        rest = _drain(c2)
    check(rest[0]["positions"][0] == expected_cursor,
          f"resumed first position {rest[0]['positions'][0]} follows cursor {expected_cursor}")
    check(rest[-1]["positions"][-1] == sum(d.size for d in store.dataset_specs()) - 1,
          "resume runs to the very end of the epoch")


# ============================================================ 5. weighted mix
def test_mix_accuracy(store: ShardStore, base_seed: int) -> None:
    print("[5a] weighted mixing proportions are exact (largest remainder)")
    datasets = [DatasetSpec("X", 100), DatasetSpec("Y", 50), DatasetSpec("Z", 25)]
    weights = (5.0, 3.0, 2.0)
    order = build_global_order(base_seed, 0, datasets, weights)
    counts = Counter(int(d) for d in order.ds_indices)
    expected = apportion(len(order), weights)
    check(tuple(counts[i] for i in range(3)) == tuple(int(x) for x in expected),
          f"realized counts {dict(counts)} == apportionment {list(expected)}")
    # Every dataset still drawn as a permutation-with-repetition, no adjacent dup
    # beyond what tiling forces.
    for d, spec in enumerate(datasets):
        locals_ = order.local_indices[order.ds_indices == d]
        check(len(locals_) == expected[d], "per-dataset slot count honored")


def test_mid_epoch_weight_change(store: ShardStore, base_seed: int) -> None:
    print("[5b] immediate mid-epoch weight change: prefix kept, suffix replanned")
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=12, batch_size=8)
    with Cluster(cfg, topology=Topology(3, 2)) as cluster:
        cluster.start_epoch(0)
        prefix_batches = []
        for batch in cluster.iter_batches():
            prefix_batches.append(batch)
            if cluster.cursor >= 40:
                break
        prefix_uids = [u for b in prefix_batches for u in b["uids"]]
        old_order = cluster.current_order()
        new_weights = (3.0, 1.0)
        cluster.set_weights(new_weights, immediate=True)
        check(cluster.current_order().replan_seq == 1, "replan_seq incremented")
        # Prefix positions are byte-identical in the new order.
        new_order = cluster.current_order()
        same_prefix = (
            np.array_equal(old_order.ds_indices[:40], new_order.ds_indices[:40])
            and np.array_equal(old_order.local_indices[:40],
                               new_order.local_indices[:40])
        )
        check(same_prefix, "consumed prefix preserved after weight change")
        suffix = _drain(cluster)
    suffix_uids = [u for b in suffix for u in b["uids"]]
    all_uids = prefix_uids + suffix_uids
    check(len(all_uids) == len(new_order), "replan preserves epoch length")
    replanned_positions = [
        p for b in prefix_batches + suffix for p in b["positions"]
    ]
    check(replanned_positions == list(range(len(new_order))),
          "replanned epoch still emitted in strict logical order")

    # The suffix must realize the new 3:1 weights exactly (largest remainder).
    from farmloader.permute import apportion
    suffix_len = len(new_order) - 40
    expected_counts = apportion(suffix_len, new_weights)
    suffix_ds = Counter(int(d) for d in new_order.ds_indices[40:])
    check(tuple(suffix_ds[i] for i in range(2)) == tuple(int(x) for x in expected_counts),
          f"suffix mix exactly 3:1 -> {dict(suffix_ds)} vs {list(expected_counts)}")

    # Checkpoint after replan must reproduce the same suffix deterministically.
    print("  … replan + checkpoint determinism")
    with Cluster(cfg, topology=Topology(3, 2)) as c2:
        c2.start_epoch(0)
        pre = []
        for batch in c2.iter_batches():
            pre.append(batch)
            if c2.cursor >= 40:
                break
        c2.set_weights(new_weights, immediate=True)
        ck = os.path.join(tempfile.mkdtemp(), "replan.json")
        c2.checkpoint(ck)
    with Cluster(cfg, topology=Topology(5, 2)) as c3:
        c3.resume(ck)
        rest3 = _drain(c3)
    rest3_uids = [u for b in rest3 for u in b["uids"]]
    check(rest3_uids == suffix_uids, "replanned suffix reproducible after resume")

    # Non-immediate change must leave the current epoch completely untouched.
    print("  … deferred weight change waits for epoch boundary")
    with Cluster(cfg, topology=Topology(2, 2)) as c4:
        c4.start_epoch(0)
        ref = _drain(c4)
    with Cluster(cfg, topology=Topology(2, 2)) as c5:
        c5.start_epoch(0)
        c5.set_weights((9.0, 0.1), immediate=False)
        got = _drain(c5)
    check([u for b in got for u in b["uids"]] == [u for b in ref for u in b["uids"]],
          "deferred weight change does not perturb the running epoch")


def test_double_replan_history(store: ShardStore, base_seed: int) -> None:
    print("[5c] two consecutive mid-epoch replans rebuild to the exact epoch length")
    from farmloader.permute import rebuild_order
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=12, batch_size=8)
    total = sum(d.size for d in store.dataset_specs())
    with Cluster(cfg, topology=Topology(3, 2)) as cluster:
        cluster.start_epoch(0)
        for batch in cluster.iter_batches():
            if cluster.cursor >= 30:
                break
        cluster.set_weights((4.0, 1.0), immediate=True)
        for batch in cluster.iter_batches():
            if cluster.cursor >= 90:
                break
        cluster.set_weights((1.0, 4.0), immediate=True)
        order = cluster.current_order()
        check(len(order) == total, "order keeps full epoch length after two replans")
        check(order.replan_seq == 2, "replan_seq reaches 2")
        # Every history segment is contiguous and non-overlapping.
        boundaries = [(h[0], h[1]) for h in order.history]
        for (_, e1), (s2, _) in zip(boundaries, boundaries[1:]):
            check(e1 == s2, f"history segments abut: {e1} == {s2}")
        check(boundaries[0][0] == 0 and boundaries[-1][1] == total,
              "history spans exactly [0, total)")
        # Rebuild purely from the recorded history.
        rebuilt = rebuild_order(
            base_seed, 0, store.dataset_specs(),
            [tuple(h) for h in order.history])
        check(len(rebuilt) == total, "rebuilt order length equals the epoch length")
        check(np.array_equal(rebuilt.ds_indices, order.ds_indices),
              "rebuilt ds sequence identical")
        check(np.array_equal(rebuilt.local_indices, order.local_indices),
              "rebuilt local sequence identical")
        # And draining still yields a clean run. The cursor advances on batch
        # boundaries, so the consumed prefix is exactly [0, cursor).
        prefix_cursor = cluster.cursor
        rest = _drain(cluster)
        seen_positions = list(range(prefix_cursor)) + [
            p for b in rest for p in b["positions"]
        ]
        check(seen_positions == list(range(total)),
              "double-replan epoch emits every position once and in order")
        check(cluster.cursor == total, "final cursor reaches the epoch end")


# ============================================================ 6. multi-epoch chaos
def test_multi_epoch_chaos(store: ShardStore, base_seed: int,
                           aug: AugmentConfig, tmpdir: str) -> None:
    print("[6] 12-epoch chaos: random topology changes, kills, checkpoints")
    rng = chaos_rng(base_seed + 99)
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=11, batch_size=8, augment=aug,
                        read_latency_ms=0.05, lease_timeout_s=5.0,
                        heartbeat_timeout_s=4.0)
    total = sum(d.size for d in store.dataset_specs())

    # Reference per-epoch uid sequences, uninterrupted single node.
    reference: dict[int, list[str]] = {}
    with Cluster(cfg, topology=Topology(1, 1)) as ref:
        for epoch in range(12):
            ref.start_epoch(epoch)
            reference[epoch] = [u for b in _drain(ref) for u in b["uids"]]

    cluster = Cluster(cfg, topology=Topology(3, 2))
    try:
        for epoch in range(12):
            # Randomly rebuild topology between epochs.
            if epoch > 0 and rng.random() < 0.5:
                topo = Topology(int(rng.integers(1, 6)), int(rng.integers(1, 4)))
                cluster.set_topology(topo)
            cluster.start_epoch(epoch)

            collected: list[str] = []
            checkpoint_done = False
            kill_fired = False
            for batch in cluster.iter_batches():
                collected.extend(batch["uids"])
                # One random checkpoint/resume per epoch at a random point.
                if (not checkpoint_done and cluster.cursor > 0
                        and rng.random() < 0.02):
                    ck = os.path.join(tmpdir, f"chaos-e{epoch}.json")
                    cluster.checkpoint(ck)
                    new_topo = Topology(int(rng.integers(1, 6)),
                                        int(rng.integers(1, 4)))
                    cluster.resume(ck, topology=new_topo)
                    checkpoint_done = True
                # Occasional hard worker kill.
                if not kill_fired and rng.random() < 0.01:
                    node = list(cluster._nodes.values())[
                        int(rng.integers(0, len(cluster._nodes)))]
                    wid = int(rng.integers(0, node.config.workers_per_node))
                    node.hard_kill_worker(wid)
                    kill_fired = True
            check(collected == reference[epoch],
                  f"epoch {epoch}: chaos stream equals reference "
                  f"(topo={cluster.topology}, ckpt={checkpoint_done}, kill={kill_fired})")
            check(len(collected) == total and len(set(collected)) == total,
                  f"epoch {epoch}: every sample exactly once")
    finally:
        cluster.close()


# ============================================================ 7. dashboard
def test_dashboard_smoke(store: ShardStore, base_seed: int) -> None:
    print("[7] dashboard serves HTML and live JSON")
    import urllib.request

    metrics = MetricsCollector()
    cfg = ClusterConfig(base_seed=base_seed, shard_root=store.root,
                        block_size=12, batch_size=8)
    server = DashboardServer(metrics, port=0)
    with Cluster(cfg, topology=Topology(2, 2), metrics=metrics) as cluster, server:
        cluster.start_epoch(0)
        _drain(cluster)
        url = server.url
        html = urllib.request.urlopen(url, timeout=5).read().decode()
        check("farmloader" in html and "app.js" in html, "index HTML served")
        js = urllib.request.urlopen(url + "app.js", timeout=5).read().decode()
        check("poll" in js, "app.js served")
        state = json.loads(
            urllib.request.urlopen(url + "api/state", timeout=5).read())
        check(len(state["epochs"]) == 1, "API reports one epoch")
        check(state["epochs"][0]["shuffle_stats"] is not None,
              "API includes shuffle stats")
        check(len(state["segments"]) > 0, "API includes segment detail")
        check("read_distribution" in state["epochs"][0],
              "API includes read-count distribution")


# ============================================================ runner
def main() -> int:
    base_seed = 20261128
    aug = AugmentConfig()
    tmp_root = tempfile.mkdtemp(prefix="farmloader-selftest-")
    shard_dir = os.path.join(tmp_root, "shards-data")
    try:
        # Two datasets, deliberately uneven and with awkward shard alignment.
        store = make_synthetic_shards(
            shard_dir, {"alpha": 137, "beta": 89},
            tile_size=8, shard_size=24,
        )
        print(f"fixture: {store.num_shards()} shards under {shard_dir}\n")

        test_apportion()
        test_node_ranges_policies()
        test_logical_order_determinism()
        test_block_plan_topology_invariance(store, base_seed)
        test_shuffle_stats_tradeoff(store, base_seed)
        test_basic_epoch_permutation(store, tmp_root, base_seed, aug)
        test_topology_independence(store, tmp_root, base_seed, aug)
        test_remainder_policies(store, base_seed)
        test_reader_crash_invariance(store, base_seed, aug)
        test_stale_result_is_discarded(store, base_seed)
        test_worker_speed_independence(store, base_seed)
        test_checkpoint_topology_change(store, base_seed, aug, tmp_root)
        test_checkpoint_restart_process(store, base_seed, tmp_root)
        test_mix_accuracy(store, base_seed)
        test_mid_epoch_weight_change(store, base_seed)
        test_double_replan_history(store, base_seed)
        test_multi_epoch_chaos(store, base_seed, aug, tmp_root)
        test_dashboard_smoke(store, base_seed)
    except Exception:
        traceback.print_exc()
        return 2
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print("\n" + "=" * 64)
    if _failures:
        print(f"FAILED ({len(_failures)} checks):")
        for f in _failures:
            print(" -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
