"""Reader processes, per-node supervision and the deterministic reorder buffer.

Fault model and guarantees
--------------------------
* Each reader process owns a persistent :class:`ShardStore` (mmap cache) and
  receives whole segments. Within a segment it reads shards sequentially.
* Every submitted segment carries a monotonically increasing *attempt*
  number. Results carrying a stale attempt number are discarded, so a
  "zombie" worker that finishes after its lease expired can never deliver a
  duplicate.
* The node only emits samples at the head of its logical range. A crash
  therefore delays (the segment is re-leased to another worker) but cannot
  reorder or duplicate the training-visible stream — properties (5) and (6).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np

from .augment import AugmentConfig
from .schedule import BlockPlan, Segment
from .shards import ShardStore

# Sentinel message types on the worker result queue.
_TASK_DONE = "done"
_TASK_ERROR = "error"


# ============================================================ worker process
def _reader_worker(
    shard_root: str,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    heartbeat_queue: mp.Queue,
    worker_id: int,
    base_seed: int,
    augment_config: AugmentConfig | None,
    read_latency_ms: float,
) -> None:
    """Top-level function of each reader process (spawn-safe)."""
    store = ShardStore(shard_root)
    heartbeat_queue.put((worker_id, time.time()))
    while True:
        task = task_queue.get()
        if task is None:
            return
        (
            epoch,
            segment_id,
            attempt,
            node_id,
            wid,
            entries,
            crash_after,
            jitter_ms,
        ) = task
        try:
            out_entries = []
            produced = 0
            for shard_id, group in _group_by_shard(entries):
                offsets = np.array([e[4] for e in group], dtype=np.int64)
                tiles = store.read_tiles(shard_id, offsets)
                labels = store.read_labels(shard_id, offsets)
                for tile, label, entry in zip(tiles, labels, group):
                    # Deterministic fault injection: die mid-segment without
                    # ever replying, exactly like an OS-level process crash.
                    if crash_after is not None and produced >= crash_after:
                        os._exit(7)
                    out_entries.append(
                        _materialize(
                            entry, tile, label, base_seed, epoch, augment_config
                        )
                    )
                    produced += 1
                    _maybe_sleep(read_latency_ms, jitter_ms)
                    heartbeat_queue.put((worker_id, time.time()))
            result_queue.put(
                (_TASK_DONE, segment_id, attempt, node_id, wid, out_entries)
            )
        except BaseException as exc:  # report and let the supervisor retry
            result_queue.put(
                (_TASK_ERROR, segment_id, attempt, node_id, wid, repr(exc))
            )


def _group_by_shard(entries: list[tuple]):
    groups: dict[str, list[tuple]] = {}
    for e in entries:
        groups.setdefault(e[3], []).append(e)
    for group in groups.values():
        group.sort(key=lambda e: e[4])  # offset order within a shard
    return list(groups.items())


def _materialize(entry, tile, label, base_seed, epoch, augment_config):
    logical_pos, ds_index, local_idx, shard_id, offset, dataset_id = entry
    if augment_config is not None:
        from .augment import apply_augment

        tile = apply_augment(
            tile,
            base_seed=base_seed,
            epoch=epoch,
            dataset_id=dataset_id,
            local_idx=local_idx,
            config=augment_config,
        )
    return (logical_pos, ds_index, local_idx, shard_id, offset, tile, int(label))


def _maybe_sleep(base_ms: float, jitter_ms: float) -> None:
    if base_ms <= 0 and jitter_ms <= 0:
        return
    # Wall-clock timing never affects correctness: ordering is enforced by
    # logical positions, not by who finishes first.
    delay = base_ms
    if jitter_ms > 0:
        delay += (os.getpid() % 97) / 97.0 * jitter_ms
    time.sleep(delay / 1000.0)


# ============================================================ reader pool
@dataclass
class _Inflight:
    segment_id: str
    worker_id: int
    attempt: int
    lease_deadline: float
    submitted_at: float
    num_samples: int


class ReaderPool:
    """Manages the OS reader processes of one node."""

    def __init__(
        self,
        *,
        shard_root: str,
        num_workers: int,
        node_id: int,
        base_seed: int,
        augment_config: AugmentConfig | None,
        read_latency_ms: float = 0.0,
        lease_timeout_s: float = 10.0,
        heartbeat_timeout_s: float = 8.0,
    ) -> None:
        self.node_id = node_id
        self.num_workers = num_workers
        self.base_seed = base_seed
        self.augment_config = augment_config
        self.read_latency_ms = read_latency_ms
        self.lease_timeout_s = lease_timeout_s
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.shard_root = shard_root

        self._mp_ctx = mp.get_context("spawn")
        self._task_queues: dict[int, mp.Queue] = {}
        self._result_queue: mp.Queue = self._mp_ctx.Queue()
        self._heartbeat_queue: mp.Queue = self._mp_ctx.Queue()
        self._procs: dict[int, mp.Process] = {}
        self._lock = threading.Lock()
        self._stopped = False
        for wid in range(num_workers):
            self._spawn_worker(wid)

    def _spawn_worker(self, wid: int) -> None:
        tq = self._mp_ctx.Queue()
        self._task_queues[wid] = tq
        p = self._mp_ctx.Process(
            target=_reader_worker,
            name=f"node{self.node_id}-reader{wid}",
            args=(
                self.shard_root,
                tq,
                self._result_queue,
                self._heartbeat_queue,
                wid,
                self.base_seed,
                self.augment_config,
                self.read_latency_ms,
            ),
            daemon=True,
        )
        p.start()
        self._procs[wid] = p

    @property
    def result_queue(self) -> mp.Queue:
        return self._result_queue

    def submit(
        self,
        *,
        worker_id: int,
        epoch: int,
        segment: Segment,
        attempt: int,
        crash_after: int | None = None,
        jitter_ms: float = 0.0,
    ) -> float:
        entries = [
            (
                e.logical_pos,
                e.ds_index,
                e.local_idx,
                e.shard_id,
                e.offset,
                segment.dataset_ids[e.ds_index],
            )
            for e in segment.entries
        ]
        task = (
            epoch,
            segment.segment_id,
            attempt,
            self.node_id,
            worker_id,
            entries,
            crash_after,
            jitter_ms,
        )
        with self._lock:
            self._task_queues[worker_id].put(task)
        return time.time()

    def alive_workers(self) -> dict[int, bool]:
        with self._lock:
            return {wid: p.is_alive() for wid, p in self._procs.items()}

    def kill_worker(self, wid: int) -> None:
        """Test-only hard kill (simulates an OS-level process crash)."""
        with self._lock:
            p = self._procs.get(wid)
            if p is not None and p.is_alive():
                p.kill()

    def replace_worker(self, wid: int) -> None:
        with self._lock:
            p = self._procs.get(wid)
            if p is not None:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=2)
            tq = self._mp_ctx.Queue()
            self._task_queues[wid] = tq
            new_p = self._mp_ctx.Process(
                target=_reader_worker,
                name=f"node{self.node_id}-reader{wid}",
                args=(
                    self.shard_root,
                    tq,
                    self._result_queue,
                    self._heartbeat_queue,
                    wid,
                    self.base_seed,
                    self.augment_config,
                    self.read_latency_ms,
                ),
                daemon=True,
            )
            new_p.start()
            self._procs[wid] = new_p

    def drain_queues(self) -> None:
        """Discard every queued task / result / heartbeat.

        Used when a node is given a brand-new plan for the same epoch
        (checkpoint resume or mid-epoch weight replan): messages belonging to
        the superseded plan must not survive and pollute the reorder buffer.
        """
        for tq in self._task_queues.values():
            while True:
                try:
                    tq.get_nowait()
                except queue.Empty:
                    break
        for q_ in (self._result_queue, self._heartbeat_queue):
            while True:
                try:
                    q_.get_nowait()
                except queue.Empty:
                    break

    def drain_heartbeats(self) -> dict[int, float]:
        beats: dict[int, float] = {}
        q = self._heartbeat_queue
        while True:
            try:
                wid, ts = q.get_nowait()
                beats[wid] = ts
            except queue.Empty:
                break
        return beats

    def shutdown(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        for tq in list(self._task_queues.values()):
            try:
                tq.put(None)
            except Exception:
                pass
        deadline = time.time() + 3
        for p in self._procs.values():
            remaining = max(0.0, deadline - time.time())
            p.join(timeout=remaining)
        for p in self._procs.values():
            if p.is_alive():
                p.kill()
        for q_ in list(self._task_queues.values()) + [
            self._result_queue,
            self._heartbeat_queue,
        ]:
            try:
                q_.close()
            except Exception:
                pass


# ============================================================ node supervisor
@dataclass
class NodeConfig:
    node_id: int
    workers_per_node: int
    read_latency_ms: float = 0.0
    read_jitter_ms: float = 0.0
    lease_timeout_s: float = 10.0
    heartbeat_timeout_s: float = 8.0
    max_attempts: int = 100


@dataclass
class _PendingSegment:
    segment: Segment
    attempt: int = 0
    inflight: _Inflight | None = None
    crash_after: int | None = None


class Node:
    """One training node: reader pool + supervisor thread + reorder buffer."""

    def __init__(
        self,
        *,
        config: NodeConfig,
        shard_root: str,
        store: ShardStore,
        base_seed: int,
        augment_config: AugmentConfig | None,
        metrics,
    ) -> None:
        self.config = config
        self.node_id = config.node_id
        self.store = store
        self.base_seed = base_seed
        self.metrics = metrics
        self._dataset_ids = [s.dataset_id for s in store.dataset_specs()]
        self.pool = ReaderPool(
            shard_root=shard_root,
            num_workers=config.workers_per_node,
            node_id=config.node_id,
            base_seed=base_seed,
            augment_config=augment_config,
            read_latency_ms=config.read_latency_ms,
            lease_timeout_s=config.lease_timeout_s,
            heartbeat_timeout_s=config.heartbeat_timeout_s,
        )
        self._cv = threading.Condition()
        self._pending: list[_PendingSegment] = []
        self._inflight: dict[str, _PendingSegment] = {}
        self._tail_pos = 0
        self._range_start = 0
        self._delivered_pos: int | None = None
        self._buffer: dict[int, tuple] = {}
        self._plan: BlockPlan | None = None
        self._epoch: int | None = None
        self._stop = False
        self._last_heartbeat: dict[int, float] = {}
        self._crash_arm: dict[int, int] = {}
        self._supervisor = threading.Thread(
            target=self._supervise,
            name=f"node{self.node_id}-supervisor",
            daemon=True,
        )
        self._supervisor.start()

    # ------------------------------------------------------------- planning
    def start_epoch(self, plan: BlockPlan, epoch: int) -> None:
        with self._cv:
            # Drop messages from any superseded plan before resetting state.
            # Holding the cv lock also freezes the supervisor's pump.
            self.pool.drain_queues()
            self._plan = plan
            self._epoch = epoch
            assignment = next(
                a for a in plan.node_assignments if a.node_id == self.node_id
            )
            self._range_start = assignment.start
            self._tail_pos = assignment.end
            self._delivered_pos = assignment.start - 1
            self._buffer.clear()
            self._inflight.clear()
            self._crash_arm.clear()
            self._last_heartbeat.clear()
            segs = sorted(
                plan.segments_for_node(self.node_id),
                key=lambda s: (s.logical_start, s.segment_id),
            )
            self._pending = [_PendingSegment(segment=s) for s in segs]
            self._cv.notify_all()

    def is_finished(self) -> bool:
        with self._cv:
            return (
                not self._pending
                and not self._inflight
                and self._delivered_pos is not None
                and self._delivered_pos >= self._tail_pos - 1
            )

    # ------------------------------------------------------------- crash API
    def crash_worker_next_segment(self, worker_id: int, crash_after: int) -> None:
        """Arm a crash: the next segment assigned to ``worker_id`` dies after
        producing ``crash_after`` tiles (test harness only)."""
        with self._cv:
            for ps in self._pending:
                if ps.segment.worker_id == worker_id and ps.inflight is None:
                    ps.crash_after = crash_after
                    return
            self._crash_arm[worker_id] = crash_after

    def hard_kill_worker(self, worker_id: int) -> None:
        self.pool.kill_worker(worker_id)
        with self._cv:
            self.metrics.record_worker_crash(
                self._epoch, self.node_id, worker_id, "hard_kill"
            )

    # ------------------------------------------------------------- supervisor
    def _supervise(self) -> None:
        while True:
            self._pump_results()
            self._pump_heartbeats()
            with self._cv:
                if self._stop:
                    return
            self._reap_dead_workers()
            self._dispatch_pending()
            self._reap_expired_leases()
            time.sleep(0.01)

    def _reap_dead_workers(self) -> None:
        """Restart any dead reader process and re-attach its queued segments.

        A hard-killed worker may still own *pending* (not yet dispatched)
        segments. Without this pass those segments would sit forever because
        dispatch skips dead workers while the lease reaper only watches
        in-flight work — a permanent head-of-line stall.
        """
        with self._cv:
            alive = self.pool.alive_workers()
            dead = [wid for wid, ok in alive.items() if not ok]
            if not dead:
                return
            num_workers = self.config.workers_per_node
            for dead_wid in dead:
                # Requeue in-flight segments first: once the replacement
                # process sends a heartbeat, lease-based reaping would no
                # longer see this worker as dead and the orphaned segment
                # would stall until its lease deadline. _requeue also restarts
                # the dead process itself.
                for ps in list(self._inflight.values()):
                    if ps.inflight is not None and ps.inflight.worker_id == dead_wid:
                        self._requeue(ps, "worker_dead")
                # Reassign every still-queued segment of this worker to the
                # next worker in the ring (load spreads as more die).
                for ps in list(self._pending):
                    if ps.segment.worker_id == dead_wid and ps.inflight is None:
                        ps.segment.worker_id = (dead_wid + 1) % num_workers
                        ps.crash_after = None
                # If no in-flight segment triggered a restart, do it here.
                if not self.pool.alive_workers().get(dead_wid, False):
                    self.pool.replace_worker(dead_wid)
                    self.metrics.record_worker_crash(
                        self._epoch, self.node_id, dead_wid, "process_restarted"
                    )
            self._last_heartbeat = {
                wid: ts for wid, ts in self._last_heartbeat.items()
                if wid not in dead
            }

    def _dispatch_pending(self) -> None:
        with self._cv:
            busy: set[int] = set()
            for ps in self._inflight.values():
                if ps.inflight is not None:
                    busy.add(ps.inflight.worker_id)
            alive = self.pool.alive_workers()
            for ps in list(self._pending):
                wid = ps.segment.worker_id
                # One outstanding segment per worker: head-of-line blocking
                # stays explicit and visible in the dashboard.
                if wid in busy or not alive.get(wid, False):
                    continue
                ps.attempt += 1
                if ps.attempt > self.config.max_attempts:
                    raise RuntimeError(
                        f"segment {ps.segment.segment_id} exceeded "
                        f"{self.config.max_attempts} attempts"
                    )
                crash_after = ps.crash_after
                if crash_after is None and wid in self._crash_arm:
                    crash_after = self._crash_arm.pop(wid)
                submitted_at = self.pool.submit(
                    worker_id=wid,
                    epoch=self._epoch,
                    segment=ps.segment,
                    attempt=ps.attempt,
                    crash_after=crash_after,
                    jitter_ms=self.config.read_jitter_ms,
                )
                ps.inflight = _Inflight(
                    segment_id=ps.segment.segment_id,
                    worker_id=wid,
                    attempt=ps.attempt,
                    lease_deadline=submitted_at + self.config.lease_timeout_s,
                    submitted_at=submitted_at,
                    num_samples=len(ps.segment),
                )
                self._inflight[ps.segment.segment_id] = ps
                self._pending.remove(ps)
                self.metrics.record_segment_submit(
                    epoch=self._epoch,
                    segment_id=ps.segment.segment_id,
                    node_id=self.node_id,
                    worker_id=wid,
                    block_index=ps.segment.block_index,
                    logical_start=ps.segment.logical_start,
                    logical_end=ps.segment.logical_end,
                    shards=sorted({e.shard_id for e in ps.segment.entries}),
                    num_samples=len(ps.segment),
                    attempt=ps.attempt,
                )

    def _pump_heartbeats(self) -> None:
        beats = self.pool.drain_heartbeats()
        if beats:
            with self._cv:
                self._last_heartbeat.update(beats)

    def _reap_expired_leases(self) -> None:
        now = time.time()
        with self._cv:
            for ps in list(self._inflight.values()):
                inf = ps.inflight
                if inf is None:
                    continue
                alive = self.pool.alive_workers().get(inf.worker_id, False)
                last = self._last_heartbeat.get(inf.worker_id)
                hb_dead = (
                    last is not None and now - last > self.config.heartbeat_timeout_s
                )
                if not alive or (hb_dead and now > inf.lease_deadline):
                    self._requeue(ps, "worker_dead" if not alive else "lease_timeout")

    def _requeue(self, ps: _PendingSegment, reason: str) -> None:
        # Called with self._cv held.
        seg_id = ps.segment.segment_id
        old_wid = ps.inflight.worker_id if ps.inflight else ps.segment.worker_id
        ps.inflight = None
        self._inflight.pop(seg_id, None)
        # Deterministic re-assignment to the next worker in the ring.
        new_wid = (old_wid + 1) % self.config.workers_per_node
        ps.segment.worker_id = new_wid
        ps.crash_after = None
        self._pending.insert(0, ps)
        if not self.pool.alive_workers().get(old_wid, False):
            self.pool.replace_worker(old_wid)
            self.metrics.record_worker_crash(
                self._epoch, self.node_id, old_wid, reason
            )
        self.metrics.record_segment_requeue(seg_id, reason)

    def _pump_results(self) -> None:
        q = self.pool.result_queue
        for _ in range(256):
            try:
                msg = q.get_nowait()
            except queue.Empty:
                return
            kind = msg[0]
            if kind == _TASK_ERROR:
                _, seg_id, attempt, _node, wid, detail = msg
                entries = []
            else:
                _, seg_id, attempt, _node, wid, entries = msg
            with self._cv:
                # Segment ids embed the epoch, so messages from a previous
                # plan match neither the inflight table nor the pending list.
                if (
                    self._inflight.get(seg_id) is None
                    and not any(ps.segment.segment_id == seg_id for ps in self._pending)
                ):
                    continue
                if kind == _TASK_ERROR:
                    ps = self._inflight.get(seg_id)
                    if (
                        ps is not None
                        and ps.inflight is not None
                        and ps.inflight.attempt == attempt
                    ):
                        self._requeue(ps, f"worker_error:{detail}")
                    continue
                ps = self._inflight.get(seg_id)
                # Stale result from an earlier attempt: discard silently so a
                # late zombie can never duplicate a sample.
                if ps is None or ps.inflight is None or ps.inflight.attempt != attempt:
                    continue
                duration = time.time() - ps.inflight.submitted_at
                for entry in entries:
                    logical_pos, ds_index, local_idx = entry[0], entry[1], entry[2]
                    self._buffer[logical_pos] = entry
                    self.metrics.record_physical_read(
                        self._epoch, self._dataset_ids[ds_index], local_idx
                    )
                ps.inflight = None
                self._inflight.pop(seg_id, None)
                self.metrics.record_segment_done(
                    segment_id=seg_id,
                    epoch=self._epoch,
                    node_id=self.node_id,
                    worker_id=wid,
                    num_samples=len(entries),
                    duration_s=duration,
                    attempt=attempt,
                )
                self._cv.notify_all()

    # ------------------------------------------------------------- output
    def next_sample(self, timeout_s: float | None = None) -> tuple | None:
        """Pop the next sample at the logical head; None when node finished."""
        deadline = None if timeout_s is None else time.time() + timeout_s
        with self._cv:
            while True:
                if self._delivered_pos is None:
                    raise RuntimeError(
                        "start_epoch() must be called before next_sample()"
                    )
                next_pos = self._delivered_pos + 1
                if next_pos >= self._tail_pos:
                    return None
                if next_pos in self._buffer:
                    entry = self._buffer.pop(next_pos)
                    self._delivered_pos = next_pos
                    ds_index = entry[1]
                    self.metrics.record_delivery(
                        self._epoch, self._dataset_ids[ds_index], entry[2]
                    )
                    self._cv.notify_all()
                    return entry
                if deadline is not None and time.time() > deadline:
                    raise TimeoutError("timed out waiting for head sample")
                wait = 1.0 if deadline is None else deadline - time.time()
                self._cv.wait(timeout=max(0.01, min(1.0, wait)))

    def progress(self) -> dict:
        with self._cv:
            assignment = next(
                a for a in self._plan.node_assignments if a.node_id == self.node_id
            )
            owned_total = assignment.end - assignment.start
            delivered = 0
            if self._delivered_pos is not None:
                delivered = max(0, self._delivered_pos - assignment.start + 1)
            return {
                "node_id": self.node_id,
                "logical_start": assignment.start,
                "logical_end": assignment.end,
                "delivered": delivered,
                "owned_total": owned_total,
                "fraction": round(delivered / owned_total, 4) if owned_total else 1.0,
                "inflight_segments": len(self._inflight),
                "queued_segments": len(self._pending),
                "buffered_samples": len(self._buffer),
                "alive_workers": dict(self.pool.alive_workers()),
            }

    def shutdown(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._supervisor.join(timeout=3)
        self.pool.shutdown()
