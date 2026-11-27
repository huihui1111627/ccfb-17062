"""End-to-end demo: build synthetic shards, run several chaotic epochs and
serve the live dashboard.

Run with:

    python -I scripts/run_demo.py --data-dir /tmp/farmloader-demo --serve

Then open the printed URL. Everything is self-contained (NumPy + stdlib only).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

# Allow running straight from a checkout without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farmloader.augment import AugmentConfig
from farmloader.cluster import Cluster, ClusterConfig, Topology
from farmloader.metrics import MetricsCollector
from farmloader.seeds import chaos_rng
from farmloader.shards import make_synthetic_shards
from farmloader.web.server import DashboardServer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--no-crash", action="store_true")
    args = ap.parse_args()

    base = os.path.abspath(args.data_dir or tempfile.mkdtemp(prefix="farmloader-demo-"))
    shard_root = os.path.join(base, "shards-data")
    os.makedirs(shard_root, exist_ok=True)
    if not os.path.exists(os.path.join(shard_root, "manifest.json")):
        make_synthetic_shards(
            shard_root,
            {"wheat": 213, "corn": 157, "soy": 98},
            tile_size=16,
            shard_size=32,
        )
        print(f"created synthetic shards under {shard_root}")

    metrics = MetricsCollector()
    cfg = ClusterConfig(
        base_seed=args.seed,
        shard_root=shard_root,
        block_size=24,
        batch_size=16,
        policy="distribute",
        augment=AugmentConfig(),
        read_latency_ms=0.2,
        lease_timeout_s=6.0,
        heartbeat_timeout_s=5.0,
    )
    rng = chaos_rng(args.seed + 7)
    server = None
    cluster = Cluster(cfg, topology=Topology(3, 3), metrics=metrics)
    if args.serve:
        server = DashboardServer(metrics, port=args.port)
        server.start()
        print(f"dashboard: {server.url}")
    try:
        for epoch in range(args.epochs):
            # Random topology between epochs, like machines joining/leaving.
            if epoch > 0 and rng.random() < 0.6:
                topo = Topology(int(rng.integers(1, 6)), int(rng.integers(1, 4)))
                cluster.set_topology(topo)
            cluster.start_epoch(epoch)
            n = 0
            for batch in cluster.iter_batches():
                n += len(batch["positions"])
                if not args.no_crash and rng.random() < 0.04:
                    node = list(cluster._nodes.values())[
                        int(rng.integers(0, len(cluster._nodes)))]
                    wid = int(rng.integers(0, node.config.workers_per_node))
                    node.hard_kill_worker(wid)
            print(f"epoch {epoch}: delivered {n} samples on {cluster.topology}")
        if args.serve:
            print("run finished; dashboard stays up for 60s ...")
            time.sleep(60)
    finally:
        cluster.close()
        if server is not None:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
