"""Thread-safe in-memory metrics, serialized to JSON for the dashboard."""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass
class SegmentEvent:
    segment_id: str
    epoch: int
    node_id: int
    worker_id: int
    block_index: int
    logical_start: int
    logical_end: int
    shards: list[str]
    num_samples: int
    state: str  # queued | running | done
    attempts: int = 0
    submit_ts: float = 0.0
    done_ts: float = 0.0
    duration_s: float = 0.0
    retried: bool = False


class MetricsCollector:
    """All instrumentation in one place; safe to call from worker threads."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.start_time = time.time()
        self.epochs: dict[int, dict] = {}
        self.segments: dict[str, SegmentEvent] = {}
        # epoch -> node -> worker -> list[(ts, samples, elapsed_s)]
        self.throughput: dict[int, dict[int, dict[int, list[tuple]]]] = (
            defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        )
        # Physical tile reads (including retried attempts):
        # epoch -> dataset_id -> Counter(local_idx)
        self.physical_reads: dict[int, dict[str, Counter]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        # Logical (training-visible) deliveries:
        # epoch -> dataset_id -> Counter(local_idx)
        self.logical_deliveries: dict[int, dict[str, Counter]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        self.crashes: list[dict] = []
        self.checkpoints: list[dict] = []
        self.weight_changes: list[dict] = []
        self.cluster_events: list[dict] = []
        self.batch_log: list[dict] = []
        self._batch_log_cap = 2000
        # epoch -> shuffle stats dict (computed by the cluster).
        self.shuffle_stats: dict[int, dict] = {}

    # ------------------------------------------------------------------ epochs
    def record_epoch_start(
        self,
        epoch: int,
        *,
        total: int,
        num_nodes: int,
        workers_per_node: int,
        block_size: int,
        policy: str,
        weights: tuple[float, ...],
        dataset_ids: list[str],
        dataset_sizes: list[int],
    ) -> None:
        with self._lock:
            self.epochs[epoch] = {
                "epoch": epoch,
                "total": total,
                "num_nodes": num_nodes,
                "workers_per_node": workers_per_node,
                "block_size": block_size,
                "policy": policy,
                "weights": list(weights),
                "dataset_ids": list(dataset_ids),
                "dataset_sizes": list(dataset_sizes),
                "start_ts": time.time(),
                "end_ts": None,
                "delivered": 0,
                "dropped": 0,
                "padded": 0,
                "state": "running",
            }

    def record_epoch_end(self, epoch: int, *, dropped: int, padded: int) -> None:
        with self._lock:
            info = self.epochs[epoch]
            info["end_ts"] = time.time()
            info["dropped"] = dropped
            info["padded"] = padded
            info["state"] = "done"

    def record_delivery(self, epoch: int, dataset_id: str, local_idx: int) -> None:
        with self._lock:
            self.logical_deliveries[epoch][dataset_id][int(local_idx)] += 1
            self.epochs[epoch]["delivered"] += 1

    def record_physical_read(
        self, epoch: int, dataset_id: str, local_idx: int
    ) -> None:
        with self._lock:
            self.physical_reads[epoch][dataset_id][int(local_idx)] += 1

    # ---------------------------------------------------------------- segments
    def record_segment_submit(
        self,
        *,
        epoch: int,
        segment_id: str,
        node_id: int,
        worker_id: int,
        block_index: int,
        logical_start: int,
        logical_end: int,
        shards: list[str],
        num_samples: int,
        attempt: int,
    ) -> None:
        with self._lock:
            ev = self.segments.get(segment_id)
            now = time.time()
            if ev is None:
                ev = SegmentEvent(
                    segment_id=segment_id,
                    epoch=epoch,
                    node_id=node_id,
                    worker_id=worker_id,
                    block_index=block_index,
                    logical_start=logical_start,
                    logical_end=logical_end,
                    shards=list(shards),
                    num_samples=num_samples,
                    state="running",
                    attempts=attempt,
                    submit_ts=now,
                )
                self.segments[segment_id] = ev
            else:
                ev.state = "running"
                ev.attempts = attempt
                ev.worker_id = worker_id
                ev.retried = attempt > 1
            self.throughput[epoch][node_id][worker_id]  # ensure keys exist

    def record_segment_done(
        self,
        *,
        segment_id: str,
        epoch: int,
        node_id: int,
        worker_id: int,
        num_samples: int,
        duration_s: float,
        attempt: int,
    ) -> None:
        with self._lock:
            ev = self.segments[segment_id]
            ev.state = "done"
            ev.done_ts = time.time()
            ev.duration_s = duration_s
            ev.attempts = max(ev.attempts, attempt)
            self.throughput[epoch][node_id][worker_id].append(
                (time.time(), int(num_samples), float(duration_s))
            )

    def record_segment_requeue(self, segment_id: str, reason: str) -> None:
        with self._lock:
            ev = self.segments[segment_id]
            ev.state = "queued"
            self.crashes.append(
                {
                    "ts": time.time(),
                    "type": "requeue",
                    "segment_id": segment_id,
                    "node_id": ev.node_id,
                    "worker_id": ev.worker_id,
                    "reason": reason,
                }
            )

    def record_worker_crash(
        self, epoch: int, node_id: int, worker_id: int, reason: str
    ) -> None:
        with self._lock:
            self.crashes.append(
                {
                    "ts": time.time(),
                    "type": "worker_crash",
                    "epoch": epoch,
                    "node_id": node_id,
                    "worker_id": worker_id,
                    "reason": reason,
                }
            )

    # ------------------------------------------------------------------ misc
    def record_batch(self, epoch: int, node_id: int, batch_positions: list[int]) -> None:
        with self._lock:
            self.batch_log.append(
                {
                    "ts": time.time(),
                    "epoch": epoch,
                    "node_id": node_id,
                    "start": int(batch_positions[0]),
                    "end": int(batch_positions[-1]) + 1,
                    "size": len(batch_positions),
                }
            )
            if len(self.batch_log) > self._batch_log_cap:
                del self.batch_log[: len(self.batch_log) - self._batch_log_cap]

    def record_checkpoint(self, path: str, payload: dict) -> None:
        with self._lock:
            self.checkpoints.append(
                {"ts": time.time(), "path": path, "cursor": payload.get("cursor")}
            )

    def record_weight_change(self, old: tuple, new: tuple, immediate: bool) -> None:
        with self._lock:
            self.weight_changes.append(
                {
                    "ts": time.time(),
                    "old": [float(x) for x in old],
                    "new": [float(x) for x in new],
                    "immediate": immediate,
                }
            )

    def record_cluster_event(self, kind: str, detail: dict) -> None:
        with self._lock:
            self.cluster_events.append({"ts": time.time(), "kind": kind, **detail})

    def record_shuffle_stats(self, epoch: int, stats: dict) -> None:
        with self._lock:
            self.shuffle_stats[int(epoch)] = dict(stats)

    # --------------------------------------------------------------- snapshot
    def read_distribution(self, epoch: int) -> dict:
        """Histogram of how many times each sample was seen (logical + physical)."""
        with self._lock:
            logical = Counter()
            for per_ds in self.logical_deliveries.get(epoch, {}).values():
                for count in per_ds.values():
                    logical[count] += 1
            physical = Counter()
            for per_ds in self.physical_reads.get(epoch, {}).values():
                for count in per_ds.values():
                    physical[count] += 1
            return {
                "logical": {str(k): v for k, v in sorted(logical.items())},
                "physical": {str(k): v for k, v in sorted(physical.items())},
            }

    def worker_throughput(self, epoch: int, window_s: float = 30.0) -> dict:
        """Tiles/sec per worker over the recent window, plus cumulative stats."""
        with self._lock:
            now = time.time()
            out: dict[str, dict] = {}
            for node_id, workers in self.throughput.get(epoch, {}).items():
                for worker_id, events in workers.items():
                    recent = [e for e in events if now - e[0] <= window_s]
                    r_samples = sum(e[1] for e in recent)
                    r_time = sum(e[2] for e in recent)
                    all_samples = sum(e[1] for e in events)
                    all_time = sum(e[2] for e in events)
                    key = f"node{node_id}/worker{worker_id}"
                    out[key] = {
                        "node_id": node_id,
                        "worker_id": worker_id,
                        "recent_tiles_per_s": round(
                            r_samples / r_time, 3) if r_time > 0 else 0.0,
                        "cumulative_tiles_per_s": round(
                            all_samples / all_time, 3) if all_time > 0 else 0.0,
                        "completed_segments": len(events),
                    }
            return out

    def snapshot(self) -> dict:
        with self._lock:
            epoch_summaries = []
            for epoch in sorted(self.epochs):
                info = dict(self.epochs[epoch])
                info["read_distribution"] = self.read_distribution(epoch)
                info["worker_throughput"] = self.worker_throughput(epoch)
                epoch_segments = [
                    s for s in self.segments.values() if s.epoch == epoch
                ]
                info["segments_total"] = len(epoch_segments)
                info["segments_done"] = sum(
                    1 for s in epoch_segments if s.state == "done"
                )
                info["shuffle_stats"] = self.shuffle_stats.get(epoch)
                epoch_summaries.append(info)
            return {
                "now": time.time(),
                "start_time": self.start_time,
                "epochs": epoch_summaries,
                "segments": [
                    {
                        "segment_id": ev.segment_id,
                        "epoch": ev.epoch,
                        "node_id": ev.node_id,
                        "worker_id": ev.worker_id,
                        "block_index": ev.block_index,
                        "logical_start": ev.logical_start,
                        "logical_end": ev.logical_end,
                        "shards": ev.shards,
                        "num_samples": ev.num_samples,
                        "state": ev.state,
                        "attempts": ev.attempts,
                        "duration_s": round(ev.duration_s, 4),
                        "retried": ev.retried,
                    }
                    for ev in sorted(
                        self.segments.values(),
                        key=lambda e: (e.epoch, e.logical_start, e.segment_id),
                    )
                ],
                "crashes": list(self.crashes),
                "checkpoints": list(self.checkpoints),
                "weight_changes": list(self.weight_changes),
                "cluster_events": list(self.cluster_events),
                "batches": list(self.batch_log[-200:]),
            }
