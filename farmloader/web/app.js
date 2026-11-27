"use strict";

let state = null;
let selectedEpoch = null;
let timer = null;

const $ = (id) => document.getElementById(id);

function fmtTime(ts) {
  if (!ts) return "-";
  return new Date(ts * 1000).toLocaleTimeString("zh-CN", { hour12: false });
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

async function poll() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    state = await res.json();
    render();
    $("status-line").textContent =
      "更新于 " + new Date().toLocaleTimeString("zh-CN", { hour12: false });
  } catch (err) {
    $("status-line").textContent = "连接失败: " + err;
  }
}

function currentEpochInfo() {
  if (!state || !state.epochs.length) return null;
  if (selectedEpoch === null) return state.epochs[state.epochs.length - 1];
  return state.epochs.find((e) => e.epoch === selectedEpoch) || null;
}

function renderEpochSelect() {
  const sel = $("epoch-select");
  const prev = sel.value;
  sel.innerHTML = "";
  for (const info of state.epochs) {
    const opt = el("option");
    opt.value = String(info.epoch);
    opt.textContent = `第 ${info.epoch} 轮 (${info.state})`;
    sel.appendChild(opt);
  }
  if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  else if (state.epochs.length) sel.value = String(state.epochs[state.epochs.length - 1].epoch);
  selectedEpoch = Number(sel.value);
  sel.onchange = () => { selectedEpoch = Number(sel.value); render(); };
}

function renderOverview(info) {
  const box = $("overview");
  box.innerHTML = "";
  if (!info) { box.textContent = "暂无轮次"; return; }
  const items = [
    ["样本总数", info.total],
    ["节点数", info.num_nodes],
    ["每节点进程数", info.workers_per_node],
    ["块大小 block_size", info.block_size],
    ["余数策略", info.policy],
    ["已交付样本", `${info.delivered} / ${info.total}`],
    ["段完成", `${info.segments_done} / ${info.segments_total}`],
    ["丢弃 / 填充", `${info.dropped} / ${info.padded}`],
    ["状态", info.state],
  ];
  for (const [k, v] of items) {
    const m = el("div", "metric");
    m.appendChild(el("div", "k", k));
    m.appendChild(el("div", "v", String(v)));
    box.appendChild(m);
  }
}

function renderNodes(info) {
  const box = $("nodes");
  box.innerHTML = "";
  if (!info) return;
  const segs = state.segments.filter((s) => s.epoch === info.epoch);
  for (let n = 0; n < info.num_nodes; n++) {
    const nodeSegs = segs.filter((s) => s.node_id === n);
    const done = nodeSegs.filter((s) => s.state === "done").length;
    const ownedStart = Math.min(...nodeSegs.map((s) => s.logical_start), 0);
    const card = el("div", "node");
    const head = el("div", "node-head");
    head.appendChild(el("strong", null, `节点 ${n}`));
    const span = el(
      "span",
      "muted",
      `段 ${done}/${nodeSegs.length} 完成 · 逻辑位置区间见段表`
    );
    head.appendChild(span);
    card.appendChild(head);

    const delivered = nodeSegs.reduce(
      (acc, s) => acc + (s.state === "done" ? s.num_samples : 0), 0);
    const total = nodeSegs.reduce((acc, s) => acc + s.num_samples, 0) || 1;
    const bar = el("div", "bar");
    const fill = el("div");
    fill.style.width = (100 * delivered / total).toFixed(1) + "%";
    bar.appendChild(fill);
    card.appendChild(bar);

    // Shards assigned to this node (dedup, capped).
    const shardSet = [...new Set(nodeSegs.flatMap((s) => s.shards))].sort();
    const chips = el("div", "shard-chips");
    for (const sid of shardSet.slice(0, 40)) chips.appendChild(el("span", "chip", sid));
    if (shardSet.length > 40)
      chips.appendChild(el("span", "chip", `+${shardSet.length - 40} 个分片`));
    card.appendChild(chips);
    box.appendChild(card);
  }
}

function renderThroughput(info) {
  const box = $("throughput");
  box.innerHTML = "";
  if (!info) return;
  const tp = info.worker_throughput || {};
  const keys = Object.keys(tp).sort();
  if (!keys.length) { box.textContent = "暂无完成的段"; return; }
  const maxV = Math.max(...keys.map((k) => tp[k].recent_tiles_per_s), 1);
  const chart = el("div", "bar-chart");
  for (const k of keys) {
    const col = el("div", "bar-col");
    const label = el("div", "l", k);
    const bar = el("div", "b");
    bar.style.height = (140 * tp[k].recent_tiles_per_s / maxV).toFixed(1) + "px";
    bar.title = `累计 ${tp[k].cumulative_tiles_per_s} tiles/s · 段 ${tp[k].completed_segments}`;
    const num = el("div", "n", String(tp[k].recent_tiles_per_s));
    col.appendChild(label); col.appendChild(bar); col.appendChild(num);
    chart.appendChild(col);
  }
  box.appendChild(chart);
}

function renderShuffle(info) {
  const box = $("shuffle");
  box.innerHTML = "";
  if (!info || !info.shuffle_stats) { box.textContent = "统计生成中…"; return; }
  const s = info.shuffle_stats;
  const rows = [
    ["块数量", s.num_blocks],
    ["块大小 block_size", s.block_size],
    ["逻辑顺序分片切换率（越高越乱）", s.logical_switch_ratio],
    ["物理顺序分片切换率（越低越顺序读）", s.physical_switch_ratio],
    ["物理读取平均连续段长度（样本数）", s.mean_physical_shard_run],
    ["逻辑/物理位置 Spearman 相关（-1~1）", s.spearman_logical_vs_physical],
    ["逻辑分片切换次数", s.logical_shard_switches],
    ["物理分片切换次数", s.physical_shard_switches],
  ];
  const kv = el("div", "kv");
  for (const [k, v] of rows) {
    const row = el("div");
    row.appendChild(el("span", "k", k));
    row.appendChild(el("span", null, String(v)));
    kv.appendChild(row);
  }
  box.appendChild(kv);
  const note = el("p", "muted",
    "调大 block_size：物理切换率下降、顺序读更好，但 Spearman 相关升高（打乱变弱）；调小则相反。");
  box.appendChild(note);
}

function renderReadDist(info) {
  const box = $("read-dist");
  box.innerHTML = "";
  if (!info) return;
  const dist = info.read_distribution || { logical: {}, physical: {} };
  for (const [kind, cls, title] of [
    ["logical", "", "逻辑（训练可见）读取次数"],
    ["physical", "physical", "物理（磁盘含重试）读取次数"],
  ]) {
    const h = el("h3", "muted", title);
    box.appendChild(h);
    const chart = el("div", "bar-chart");
    const entries = Object.entries(dist[kind] || {});
    if (!entries.length) { chart.textContent = "暂无数据"; box.appendChild(chart); continue; }
    const maxV = Math.max(...entries.map(([, v]) => v), 1);
    for (const [times, count] of entries) {
      const col = el("div", "bar-col " + cls);
      col.appendChild(el("div", "l", `${times} 次`));
      const bar = el("div", "b");
      bar.style.height = (140 * count / maxV).toFixed(1) + "px";
      col.appendChild(bar);
      col.appendChild(el("div", "n", String(count)));
      chart.appendChild(col);
    }
    box.appendChild(chart);
  }
}

function renderSegments(info) {
  const tbody = document.querySelector("#segment-table tbody");
  tbody.innerHTML = "";
  if (!info) return;
  const rows = state.segments.filter((s) => s.epoch === info.epoch).slice(0, 500);
  for (const s of rows) {
    const tr = el("tr");
    const cells = [
      s.segment_id,
      String(s.node_id),
      String(s.worker_id),
      `[${s.logical_start}, ${s.logical_end})`,
      s.shards.slice(0, 3).join(", ") + (s.shards.length > 3 ? ` +${s.shards.length - 3}` : ""),
      String(s.num_samples),
    ];
    for (const c of cells) tr.appendChild(el("td", null, c));
    const stateTd = el("td", "state-" + s.state, s.state);
    tr.appendChild(stateTd);
    const attTd = el("td", s.retried ? "retried" : null, String(s.attempts));
    tr.appendChild(attTd);
    tr.appendChild(el("td", null, s.duration_s ? String(s.duration_s) : "-"));
    tbody.appendChild(tr);
  }
}

function renderEvents() {
  const box = $("events");
  box.innerHTML = "";
  const events = [];
  for (const c of state.crashes)
    events.push([c.ts, c.type, `节点${c.node_id} 进程${c.worker_id}: ${c.reason}${c.segment_id ? " · " + c.segment_id : ""}`]);
  for (const c of state.checkpoints)
    events.push([c.ts, "checkpoint", `${c.path} @ cursor=${c.cursor}`]);
  for (const w of state.weight_changes)
    events.push([w.ts, "replan", `权重 ${w.old.join(":")} → ${w.new.join(":")} (${w.immediate ? "立即" : "下轮生效"})`]);
  for (const e of state.cluster_events)
    events.push([e.ts, e.kind, JSON.stringify(e).slice(0, 160)]);
  events.sort((a, b) => a[0] - b[0]);
  if (!events.length) { box.textContent = "暂无事件"; return; }
  for (const [ts, kind, text] of events.slice(-300).reverse()) {
    const row = el("div", "event ev-" + kind);
    row.appendChild(el("span", "t", fmtTime(ts)));
    row.appendChild(el("span", null, `[${kind}] ${text}`));
    box.appendChild(row);
  }
}

function render() {
  renderEpochSelect();
  const info = currentEpochInfo();
  renderOverview(info);
  renderNodes(info);
  renderThroughput(info);
  renderShuffle(info);
  renderReadDist(info);
  renderSegments(info);
  renderEvents();
}

$("auto-refresh").onchange = (e) => {
  if (e.target.checked) timer = setInterval(poll, 1000);
  else clearInterval(timer);
};
poll();
timer = setInterval(poll, 1000);
