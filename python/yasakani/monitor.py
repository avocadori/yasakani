# SPDX-License-Identifier: Apache-2.0
"""A small live monitor for ``yasakani serve`` (added in the HIP port, 2026-11-20): ``GET /monitor`` is a page that shows the state
of the model, the speed, the machine (GPU, CPU, disk, memory) and the last requests; ``GET /monitor/stats`` is the JSON it reads
twice a second.

What is exact and what is estimated: the numbers of a finished request are the engine's own (the ``timings`` object of the answer).
While a request runs, the server only sees pieces of text, so the live tokens/s counts the tokens of each piece with the tokenizer
(an estimate; pieces that were held back by a stop or tool-call filter arrive late).  Neither prompts nor answers are kept here:
only counts and times.  The readings of the machine come from /sys and /proc (Linux, an AMD card); what cannot be read is left out.
"""
from __future__ import annotations

import collections
import glob
import os
import threading
import time
from typing import Callable, Optional

RECENT = 40            # finished requests kept
WINDOW_S = 2.0         # the live rate is the mean over this many seconds
KEEP_S = 120.0         # per-second history for the chart
PCIE_GEN = {"2.5": 1, "5.0": 2, "8.0": 3, "16.0": 4, "32.0": 5, "64.0": 6}


def _read(path: str) -> Optional[str]:
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _int(path: str) -> Optional[int]:
    try:
        return int(_read(path) or "")
    except ValueError:
        return None


class SysStats:
    """The machine, read at most once a second: the GPU that holds the model (the first card with VRAM counters), CPU, disk, RAM."""

    def __init__(self):
        self._lock = threading.Lock()
        self._at = 0.0
        self._last: dict = {}
        self._cpu = None                                    # (busy, total) of the last reading
        self._disk = None                                   # (time, sectors read, sectors written)
        self.gpu = next((d for d in sorted(glob.glob("/sys/class/drm/card*/device")) if os.path.exists(d + "/mem_info_vram_total")), None)
        self.hwmon = next(iter(sorted(glob.glob(self.gpu + "/hwmon/hwmon*"))), None) if self.gpu else None
        self.static: dict = {}
        if self.gpu:
            p, best = os.path.realpath(self.gpu), None
            for _ in range(4):                              # the card sits behind its own bridges: the widest link on the way up
                s, w = (_read(p + "/current_link_speed") or "").split(" ")[0], _int(p + "/current_link_width")
                if s in PCIE_GEN and w and (best is None or (PCIE_GEN[s], w) > best):
                    best = (PCIE_GEN[s], w)
                p = os.path.dirname(p)
            if best:
                self.static.update(pcie_gen=best[0], pcie_width=best[1])
            name = (_read(self.gpu + "/product_name") or "").strip()
            self.static["gpu_name"] = name or ("AMD Radeon" if _read(self.gpu + "/vendor") == "0x1002" else "GPU")
        threads, cores = os.cpu_count() or 0, set()
        try:
            phys = core = None
            with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys = line.split(":")[1].strip()
                    elif line.startswith("core id"):
                        core = line.split(":")[1].strip()
                        cores.add((phys, core))
        except OSError:
            pass
        self.static.update(cpu_threads=threads, cpu_cores=len(cores) or threads)

    def read(self) -> dict:
        now = time.time()
        with self._lock:
            if now - self._at < 0.9:
                return self._last
            d = dict(self.static)
            if self.gpu:
                for key, name, div in (("gpu_load", "gpu_busy_percent", 1), ("vram_used", "mem_info_vram_used", 1), ("vram_total", "mem_info_vram_total", 1)):
                    v = _int(self.gpu + "/" + name)
                    if v is not None:
                        d[key] = v // div
            if self.hwmon:
                t = _int(self.hwmon + "/temp1_input")
                w = _int(self.hwmon + "/power1_average")
                w = _int(self.hwmon + "/power1_input") if w is None else w
                cap = _int(self.hwmon + "/power1_cap")
                if t is not None:
                    d["gpu_temp"] = round(t / 1000)
                if w is not None:
                    d["power_w"] = round(w / 1e6)
                if cap:
                    d["power_cap_w"] = round(cap / 1e6)
            try:
                with open("/proc/stat", encoding="ascii") as f:
                    v = [int(x) for x in f.readline().split()[1:9]]
                busy, total = sum(v) - v[3] - v[4], sum(v)
                if self._cpu and total > self._cpu[1]:
                    d["cpu"] = round(100.0 * (busy - self._cpu[0]) / (total - self._cpu[1]), 1)
                self._cpu = (busy, total)
            except (OSError, ValueError, IndexError):
                pass
            try:
                rd = wr = 0
                with open("/proc/diskstats", encoding="ascii") as f:
                    for line in f:
                        p = line.split()
                        n = p[2]
                        whole = (n.startswith("nvme") and "p" not in n[4:]) or (n.startswith("sd") and n[-1].isalpha())
                        if whole:
                            rd, wr = rd + int(p[5]), wr + int(p[9])
                if self._disk and now > self._disk[0]:
                    dt = now - self._disk[0]
                    d["disk_read"] = round((rd - self._disk[1]) * 512 / 1e6 / dt, 1)
                    d["disk_write"] = round((wr - self._disk[2]) * 512 / 1e6 / dt, 1)
                self._disk = (now, rd, wr)
            except (OSError, ValueError, IndexError):
                pass
            try:
                mem = {}
                with open("/proc/meminfo", encoding="ascii") as f:
                    for line in f:
                        k, v = line.split(":", 1)
                        if k in ("MemTotal", "MemAvailable"):
                            mem[k] = int(v.split()[0]) * 1024
                if len(mem) == 2:
                    d.update(ram_total=mem["MemTotal"], ram_used=mem["MemTotal"] - mem["MemAvailable"])
            except (OSError, ValueError):
                pass
            self._at, self._last = now, d
            return d


class Monitor:
    def __init__(self, count_tokens: Optional[Callable[[str], int]] = None):
        self._lock = threading.Lock()
        self._count = count_tokens
        self._active = {}                                   # id -> dict
        self._events = collections.deque()                  # (time, tokens) of the pieces of the last KEEP_S seconds
        self._recent = collections.deque(maxlen=RECENT)
        self._next = 1
        self._total_requests = 0
        self._total_tokens = 0
        self._started = time.time()
        self._waiting = 0                                   # requests that wait for the one being generated
        self._sys = SysStats()

    def set_counter(self, count_tokens: Callable[[str], int]) -> None:
        self._count = count_tokens

    def wait(self, n: int) -> None:
        """+1 when a request starts to wait for the engine, -1 when it has it."""
        with self._lock:
            self._waiting = max(0, self._waiting + n)

    def begin(self, prompt_tokens: int) -> int:
        with self._lock:
            rid = self._next
            self._next += 1
            self._active[rid] = dict(id=rid, t0=time.time(), t_first=None, prompt_tokens=int(prompt_tokens), tokens=0, chars=0)
            return rid

    def piece(self, rid: int, text) -> None:
        if not isinstance(text, str) or not text:
            return
        n = 0
        if self._count is not None:
            try:
                n = int(self._count(text))
            except Exception:                               # noqa: BLE001 - the monitor must never break a request
                n = 0
        if n <= 0:
            n = max(1, len(text) // 3)
        now = time.time()
        with self._lock:
            a = self._active.get(rid)
            if a is None:
                return
            if a["t_first"] is None:
                a["t_first"] = now
            a["tokens"] += n
            a["chars"] += len(text)
            self._events.append((now, n))
            while self._events and self._events[0][0] < now - KEEP_S:
                self._events.popleft()

    def end(self, rid: int, usage=None, timings: Optional[dict] = None, error: Optional[str] = None) -> None:
        now = time.time()
        with self._lock:
            a = self._active.pop(rid, None)
            if a is None:
                return
            t = timings or {}
            rec = dict(id=rid, at=now, seconds=round(now - a["t0"], 3), error=error,
                       prompt_tokens=a["prompt_tokens"] if usage is None else int(getattr(usage, "prompt_tokens", a["prompt_tokens"])),
                       cached_tokens=int(t.get("cache_n", 0) or 0),
                       prompt_per_second=round(float(t.get("prompt_per_second", 0.0) or 0.0), 1),
                       prompt_ms=round(float(t.get("prompt_ms", 0.0) or 0.0), 1),
                       tokens=int(t.get("predicted_n", a["tokens"]) or 0),
                       tokens_per_second=round(float(t.get("predicted_per_second", 0.0) or 0.0), 1),
                       tokens_per_pass=None, finish=getattr(usage, "finish", None) if usage is not None else None)
            passes = getattr(usage, "passes", 0) if usage is not None else 0
            if passes:
                rec["tokens_per_pass"] = round(rec["tokens"] / passes, 2)
            self._recent.appendleft(rec)
            self._total_requests += 1
            self._total_tokens += rec["tokens"]

    def snapshot(self) -> dict:
        now = time.time()
        try:
            machine = self._sys.read()
        except Exception:                                   # noqa: BLE001 - a reading that fails is left out
            machine = {}
        with self._lock:
            live = sum(n for t, n in self._events if t >= now - WINDOW_S) / WINDOW_S
            buckets = [0] * 60
            for t, n in self._events:
                k = int(now - t)
                if 0 <= k < 60:
                    buckets[59 - k] += n
            active = []
            for a in self._active.values():
                gen = (now - a["t_first"]) if a["t_first"] else 0.0
                active.append(dict(id=a["id"], seconds=round(now - a["t0"], 1), prompt_tokens=a["prompt_tokens"],
                                   phase="generating" if a["t_first"] else "reading the prompt", tokens=a["tokens"],
                                   tokens_per_second=round(a["tokens"] / gen, 1) if gen > 0.25 else None))
            return dict(now=now, uptime_s=round(now - self._started), live_tokens_per_second=round(live, 1), history=buckets,
                        active=active, recent=list(self._recent), total_requests=self._total_requests,
                        total_tokens=self._total_tokens, waiting=self._waiting, machine=machine)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>YASAKANI monitor</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%2310241d'/%3E%3Cpath d='M40 9a17 17 0 0 1 2 33.9c-7 1-9.5 4.6-11 9.1a8 8 0 0 1-15.5-3.5c1-9 5-14 8.5-18.5a17 17 0 0 1 16-21z' fill='%234fd1a5'/%3E%3Ccircle cx='40' cy='26' r='6' fill='%2310241d'/%3E%3C/svg%3E">
<style>
:root { --bg:#f7f8fa; --fg:#15171c; --mut:#6b7280; --card:#ffffff; --line:#e6e8ec; --soft:#f0f1f4; --green:#12b886; --dgreen:#0b7a5b; --blue:#2196f3; --amber:#e8a013; --red:#e5484d; --shadow:0 1px 2px rgba(16,24,40,.04), 0 2px 8px rgba(16,24,40,.04); }
:root[data-theme="dark"] { --bg:#0f1115; --fg:#eceef2; --mut:#98a2b3; --card:#181b21; --line:#2a2f38; --soft:#232730; --shadow:none; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0f1115; --fg:#eceef2; --mut:#98a2b3; --card:#181b21; --line:#2a2f38; --soft:#232730; --shadow:none; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 "Lexend", "Segoe UI", system-ui, "Yu Gothic UI", sans-serif; }
header { display:flex; align-items:center; gap:14px; padding:8px 14px; border-bottom:1px solid var(--line); background:var(--card); }
header .name { font-weight:800; font-size:17px; letter-spacing:.2px; }
header .tabs { display:flex; gap:2px; padding:4px; border:1px solid var(--line); border-radius:12px; background:var(--soft); }
header .tabs span { padding:5px 14px; border-radius:9px; color:var(--mut); font-weight:500; }
header .tabs span.on { background:var(--card); color:var(--fg); font-weight:700; box-shadow:var(--shadow); }
header .sp { flex:1; }
.pill { display:inline-flex; align-items:center; gap:7px; padding:5px 13px; border:1px solid var(--line); border-radius:999px; font-size:12.5px; background:var(--card); }
.pill i { width:7px; height:7px; border-radius:50%; background:var(--amber); display:inline-block; } .pill.ok i { background:var(--green); } .pill.bad i { background:var(--red); }
button.th { border:0; background:none; color:var(--mut); font-size:17px; cursor:pointer; padding:4px 8px; }
main { padding:24px 12px 40px; max-width:1500px; margin:0 auto; }
.card { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:20px; box-shadow:var(--shadow); min-width:0; }
.state { margin-bottom:20px; padding:22px 20px 18px; }
.state h2 { display:inline-block; margin:0 14px 0 0; font-size:16px; font-weight:800; vertical-align:middle; }
.chip { display:inline-flex; align-items:center; gap:6px; padding:3px 11px; border-radius:999px; font-size:12px; font-weight:600; margin-right:6px; background:var(--soft); opacity:.55; }
.chip i { width:5px; height:5px; border-radius:50%; background:currentColor; display:inline-block; }
.chip.on { opacity:1; outline:1px solid var(--line); }
.c-idle { color:var(--fg); } .c-unloaded { color:var(--mut); } .c-reading { color:var(--blue); } .c-generating { color:var(--green); } .c-queued { color:var(--amber); } .c-error { color:var(--red); }
#stext { margin:18px 0 12px; font-weight:500; }
.prog { height:6px; border-radius:3px; background:var(--soft); overflow:hidden; }
.prog b { display:block; height:100%; width:0; border-radius:3px; background:var(--green); }
.prog.run b { width:35%; animation:slide 1.3s ease-in-out infinite; } .prog.read b { background:var(--blue); }
@keyframes slide { 0% { margin-left:-35%; } 100% { margin-left:100%; } }
@media (prefers-reduced-motion: reduce) { .prog.run b { animation:none; width:100%; } }
.grid { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:18px; margin-bottom:20px; }
@media (max-width:1100px) { .grid { grid-template-columns:repeat(3, minmax(0, 1fr)); } } @media (max-width:640px) { .grid { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
.m { display:flex; flex-direction:column; min-height:180px; }
.m .k { color:var(--fg); font-weight:500; font-size:13px; margin-bottom:10px; display:flex; align-items:center; gap:8px; }
.m .k svg { width:16px; height:16px; stroke:var(--mut); fill:none; stroke-width:1.6; stroke-linecap:round; stroke-linejoin:round; }
.m .v { font-size:32px; font-weight:800; line-height:1.1; font-variant-numeric:tabular-nums; letter-spacing:-.5px; }
.m .v small { font-size:12px; font-weight:500; color:var(--mut); margin-left:3px; letter-spacing:0; }
.m .s { color:var(--mut); font-size:12px; margin-top:10px; } .m .name { font-weight:700; font-size:13px; word-break:break-word; }
.m svg.sl { width:100%; height:44px; margin-top:auto; display:block; }
.two { display:flex; justify-content:space-between; } .two div:last-child { text-align:right; }
.low { display:grid; grid-template-columns:minmax(280px, 3fr) 7fr; gap:18px; } @media (max-width:900px) { .low { grid-template-columns:1fr; } }
h3 { margin:0 0 14px; font-size:15px; font-weight:800; }
.donut { position:relative; width:150px; margin:14px auto 18px; } .donut svg { width:150px; height:130px; display:block; }
.donut div { position:absolute; left:0; right:0; top:48px; text-align:center; } .donut b { font-size:21px; font-weight:800; display:block; } .donut span { color:var(--mut); font-size:11px; }
.leg { display:flex; justify-content:space-between; font-size:13px; margin:5px 0; color:var(--fg); } .leg span:last-child { color:var(--mut); font-variant-numeric:tabular-nums; }
.leg i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:9px; }
.bar { margin-top:16px; } .bar .leg { font-weight:600; } .bar .t { height:5px; border-radius:3px; background:var(--soft); overflow:hidden; margin-top:6px; } .bar .t b { display:block; height:100%; border-radius:3px; background:var(--green); width:0; }
.tw { overflow-x:auto; } table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; font-size:13px; }
th, td { text-align:right; padding:10px 8px; border-bottom:1px solid var(--line); white-space:nowrap; } th { color:var(--mut); font-weight:500; font-size:11px; letter-spacing:.6px; text-transform:uppercase; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align:left; } td.none { text-align:left; } .err { color:var(--red); } .okc { color:var(--dgreen); }
</style></head><body>
<header><span class="name">YASAKANI</span><div class="tabs"><span class="on">Monitor</span></div><span class="sp"></span>
<span class="pill" id="pill"><i></i><span id="pilltext">Connecting</span></span><button class="th" id="th" title="Light / dark" aria-label="Light or dark">&#9790;</button></header>
<main>
<div class="card state"><h2>Model state</h2>
<span class="chip c-idle" data-s="idle"><i></i>Idle</span><span class="chip c-unloaded" data-s="unloaded"><i></i>Unloaded</span><span class="chip c-reading" data-s="reading"><i></i>Reading</span><span class="chip c-generating" data-s="generating"><i></i>Generating</span><span class="chip c-queued" data-s="queued"><i></i>Queued</span><span class="chip c-error" data-s="error"><i></i>Error</span>
<div id="stext">Connecting</div><div class="prog" id="prog"><b></b></div></div>
<div class="grid">
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/></svg>Model</div><div class="name" id="model">&ndash;</div><div class="s" id="modelsub"></div><div class="s" id="avg">Averages start with the first request.</div></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><path d="M4 16a8 8 0 1 1 16 0M12 16l4-5"/></svg>Speed</div><div class="two"><div><div class="v" id="dec">&ndash;</div><div class="s">Decode</div></div><div><div class="v" id="pre">&ndash;</div><div class="s">Prefill</div></div></div><svg class="sl" id="g-speed"></svg></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><rect x="3" y="6" width="18" height="11" rx="2"/><path d="M7 20h10M8 10h3v3H8z"/></svg>GPU load</div><div class="v"><span id="gpu">&ndash;</span><small>%</small></div><div class="s" id="gpuname"></div><svg class="sl" id="g-gpu"></svg></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><path d="M12 4l8 4-8 4-8-4zM4 12l8 4 8-4M4 16l8 4 8-4"/></svg>VRAM</div><div class="v"><span id="vram">&ndash;</span><small id="vramt"></small></div><div class="s" id="vramsub"></div><svg class="sl" id="g-vram"></svg></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><path d="M10 14V5a2 2 0 0 1 4 0v9a4 4 0 1 1-4 0z"/></svg>GPU temp</div><div class="v"><span id="temp">&ndash;</span><small>&deg;C</small></div><div class="s">&nbsp;</div><svg class="sl" id="g-temp"></svg></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><path d="M13 3L5 14h6l-1 7 8-11h-6z"/></svg>Power</div><div class="v"><span id="pow">&ndash;</span><small>W</small></div><div class="s" id="powsub"></div><svg class="sl" id="g-pow"></svg></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><path d="M9 15l6-6M10 6l1-1a5 5 0 0 1 7 7l-1 1M14 18l-1 1a5 5 0 0 1-7-7l1-1"/></svg>PCIe</div><div class="v"><span id="pcie">&ndash;</span><small id="pciew"></small></div><div class="s">&nbsp;</div><svg class="sl" id="g-pcie"></svg></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="1"/><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"/></svg>CPU</div><div class="v"><span id="cpu">&ndash;</span><small>%</small></div><div class="s" id="cpusub"></div><svg class="sl" id="g-cpu"></svg></div>
<div class="card m"><div class="k"><svg viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="10" rx="2"/><path d="M7 12h6M17 12h.5"/></svg>Disk read</div><div class="v"><span id="disk">&ndash;</span><small>MB/s</small></div><div class="s" id="disksub"></div><svg class="sl" id="g-disk"></svg></div>
</div>
<div class="low">
<div class="card"><h3>Context fill</h3>
<div class="donut"><svg viewBox="0 0 150 130"><path id="arc0" fill="none" stroke-width="13" stroke-linecap="round"/><path id="arc1" fill="none" stroke-width="13" stroke-linecap="round"/><path id="arc2" fill="none" stroke-width="13"/><path id="arc3" fill="none" stroke-width="13"/></svg><div><b id="fill">0%</b><span id="fillsub">0 / 0</span></div></div>
<div class="leg"><span><i style="background:var(--green)"></i>Cached</span><span id="l-c">0</span></div>
<div class="leg"><span><i style="background:var(--dgreen)"></i>Reading</span><span id="l-r">0</span></div>
<div class="leg"><span><i style="background:var(--blue)"></i>Answer</span><span id="l-a">0</span></div>
<div class="leg"><span><i style="background:var(--soft)"></i>Free</span><span id="l-f">0</span></div>
<div class="bar"><div class="leg"><span>VRAM</span><span id="b-v">&ndash;</span></div><div class="t"><b id="bb-v"></b></div></div>
<div class="bar"><div class="leg"><span>System RAM</span><span id="b-r">&ndash;</span></div><div class="t"><b id="bb-r"></b></div></div>
<div class="bar"><div class="leg"><span>GPU temperature</span><span id="b-t">&ndash;</span></div><div class="t"><b id="bb-t" style="background:var(--amber)"></b></div></div>
</div>
<div class="card"><h3>Recent requests</h3><div class="tw"><table><thead><tr><th>Time</th><th>Status</th><th>Prompt</th><th>Reused</th><th>Output</th><th>Prefill t/s</th><th>Decode t/s</th><th>Duration</th></tr></thead><tbody id="rows"><tr><td class="none" colspan="8">No requests yet</td></tr></tbody></table></div></div>
</div>
</main>
<script>
const $ = id => document.getElementById(id), N = 90, H = {};
const root = document.documentElement;
try { const t = localStorage.getItem('yskn-theme'); if (t) root.dataset.theme = t; } catch (e) {}
$('th').onclick = () => { const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark'; try { localStorage.setItem('yskn-theme', root.dataset.theme); } catch (e) {} };
const fmt = n => n == null ? '\\u2013' : Number(n).toLocaleString('en-US');
const kfmt = n => n >= 1000 ? Math.round(n / 1024) + 'K' : String(n);
function push(key, v) { const a = H[key] || (H[key] = []); a.push(v == null ? 0 : v); if (a.length > N) a.shift(); return a; }
function spark(id, key, v, color, max, fill) {
  const a = push(key, v), el = $(id), W = 300, Hh = 44, top = Math.max(max || 0, ...a) || 1;
  const pts = a.map((y, i) => ((N - a.length + i) / (N - 1) * W).toFixed(1) + ',' + (Hh - 3 - (y / top) * (Hh - 8)).toFixed(1));
  el.setAttribute('viewBox', '0 0 ' + W + ' ' + Hh); el.setAttribute('preserveAspectRatio', 'none');
  const x0 = ((N - a.length) / (N - 1) * W).toFixed(1);
  el.innerHTML = (fill ? '<polygon points="' + x0 + ',' + Hh + ' ' + pts.join(' ') + ' ' + W + ',' + Hh + '" fill="' + color + '" opacity=".14"/>' : '') +
    '<polyline points="' + pts.join(' ') + '" fill="none" stroke="' + color + '" stroke-width="1.6" vector-effect="non-scaling-stroke"/>';
}
function arc(el, a0, a1, color) {            // a 270 degree gauge, open at the bottom; a0 and a1 in 0..1
  const cx = 75, cy = 72, r = 58, ang = f => (135 + 270 * f) * Math.PI / 180, p = f => (cx + r * Math.cos(ang(f))).toFixed(2) + ' ' + (cy + r * Math.sin(ang(f))).toFixed(2);
  if (a1 - a0 < 0.002) { el.setAttribute('d', ''); return; }
  el.setAttribute('d', 'M' + p(a0) + ' A' + r + ' ' + r + ' 0 ' + ((a1 - a0) * 270 > 180 ? 1 : 0) + ' 1 ' + p(a1)); el.setAttribute('stroke', color);
}
function setState(name) { document.querySelectorAll('.chip').forEach(c => c.classList.toggle('on', c.dataset.s === name)); }
function td(tr, t, cls) { const d = document.createElement('td'); d.textContent = t; if (cls) d.className = cls; tr.appendChild(d); }
function mean(a) { return a.length ? a.reduce((x, y) => x + y, 0) / a.length : null; }
let errorUntil = 0, lastId = 0;
async function tick() {
  let s;
  try { const r = await fetch('monitor/stats', {cache: 'no-store'}); if (!r.ok) throw new Error(r.status); s = await r.json(); }
  catch (e) { $('pill').className = 'pill'; $('pilltext').textContent = 'Server not reachable'; setState(''); $('stext').textContent = 'The server does not answer'; $('prog').className = 'prog'; return; }
  const m = s.machine || {}, a = s.active[0], last = s.recent[0], ctx = s.max_context || 0;
  $('pill').className = 'pill ' + (s.loaded ? 'ok' : ''); $('pilltext').textContent = s.loaded ? 'Server ready' : 'Model loading';
  if (last && last.id !== lastId) { lastId = last.id; if (last.error && last.error !== 'stopped') errorUntil = Date.now() + 8000; }
  let st = 'idle', text = 'Waiting for a request', prog = 'prog';
  if (!s.loaded) { st = 'unloaded'; text = 'The model is loading'; }
  else if (a && a.phase === 'generating') { st = 'generating'; text = 'Generating \\u00b7 ' + fmt(a.tokens) + ' tokens' + (a.tokens_per_second ? ' \\u00b7 ' + a.tokens_per_second.toFixed(1) + ' tok/s' : ''); prog = 'prog run'; }
  else if (a) { st = 'reading'; text = 'Reading the prompt \\u00b7 ' + fmt(a.prompt_tokens) + ' tokens \\u00b7 ' + a.seconds.toFixed(0) + ' s'; prog = 'prog run read'; }
  else if (s.waiting > 0) { st = 'queued'; text = 'A request waits for the engine'; }
  else if (Date.now() < errorUntil) { st = 'error'; text = 'The last request ended with an error'; }
  if (a && s.waiting > 0) text += ' \\u00b7 ' + s.waiting + ' queued';
  setState(st); $('stext').textContent = text; $('prog').className = prog;
  $('model').textContent = s.model || '\\u2013';
  $('modelsub').textContent = (ctx ? kfmt(ctx) + ' context \\u00b7 ' : '') + 'engine v' + (s.version || '?');
  const dAvg = mean(s.recent.filter(q => q.tokens >= 16 && q.tokens_per_second > 0).map(q => q.tokens_per_second));
  const pAvg = mean(s.recent.filter(q => q.prompt_tokens - q.cached_tokens >= 256 && q.prompt_per_second > 0).map(q => q.prompt_per_second));
  $('avg').textContent = s.total_requests ? 'Average ' + (dAvg ? dAvg.toFixed(0) : '\\u2013') + ' t/s decode \\u00b7 ' + (pAvg ? pAvg.toFixed(0) : '\\u2013') + ' t/s prefill \\u00b7 ' + fmt(s.total_requests) + ' requests'
                                         : 'Averages start with the first request.';
  const dec = a && a.phase === 'generating' ? s.live_tokens_per_second : (last ? last.tokens_per_second : null);
  const pre = last && last.prompt_per_second ? last.prompt_per_second : null;
  $('dec').textContent = dec ? dec.toFixed(0) : '\\u2013'; $('pre').textContent = pre ? pre.toFixed(0) : '\\u2013';
  spark('g-speed', 'speed', a ? s.live_tokens_per_second : 0, 'var(--dgreen)', 50);
  $('gpu').textContent = m.gpu_load == null ? '\\u2013' : m.gpu_load; $('gpuname').textContent = m.gpu_name || ''; spark('g-gpu', 'gpu', m.gpu_load, 'var(--green)', 100);
  if (m.vram_total) { const u = m.vram_used / 2 ** 30, t = m.vram_total / 2 ** 30;
    $('vram').textContent = u.toFixed(1); $('vramt').textContent = '/ ' + t.toFixed(0) + ' GB'; $('vramsub').textContent = (t - u).toFixed(1) + ' GB free';
    spark('g-vram', 'vram', u, 'var(--green)', t, true); $('b-v').textContent = u.toFixed(1) + ' / ' + t.toFixed(0) + ' GB'; $('bb-v').style.width = (100 * u / t) + '%'; }
  $('temp').textContent = m.gpu_temp == null ? '\\u2013' : m.gpu_temp; spark('g-temp', 'temp', m.gpu_temp, 'var(--amber)', 100, true);
  if (m.gpu_temp != null) { $('b-t').textContent = m.gpu_temp + ' \\u00b0C'; $('bb-t').style.width = Math.min(100, m.gpu_temp) + '%'; }
  $('pow').textContent = m.power_w == null ? '\\u2013' : m.power_w; $('powsub').textContent = m.power_cap_w ? 'of ' + m.power_cap_w + ' W limit' : ''; spark('g-pow', 'pow', m.power_w, 'var(--green)', m.power_cap_w || 100);
  $('pcie').textContent = m.pcie_gen ? 'Gen' + m.pcie_gen : '\\u2013'; $('pciew').textContent = m.pcie_width ? 'x' + m.pcie_width : ''; spark('g-pcie', 'pcie', m.pcie_gen || 0, 'var(--blue)', 6);
  $('cpu').textContent = m.cpu == null ? '\\u2013' : m.cpu.toFixed(0); $('cpusub').textContent = m.cpu_cores ? m.cpu_cores + ' cores \\u00b7 ' + m.cpu_threads + ' threads' : ''; spark('g-cpu', 'cpu', m.cpu, 'var(--green)', 100);
  $('disk').textContent = m.disk_read == null ? '\\u2013' : m.disk_read.toFixed(1); $('disksub').textContent = m.disk_write == null ? '' : 'write ' + m.disk_write.toFixed(1) + ' MB/s'; spark('g-disk', 'disk', m.disk_read, 'var(--blue)', 10);
  if (m.ram_total) { const u = m.ram_used / 2 ** 30, t = m.ram_total / 2 ** 30; $('b-r').textContent = u.toFixed(1) + ' / ' + t.toFixed(0) + ' GB'; $('bb-r').style.width = (100 * u / t) + '%'; }
  let c = 0, r = 0, ans = 0;                  // the running request, else the last one
  if (a) { r = a.prompt_tokens; ans = a.tokens; } else if (last && !last.error) { c = last.cached_tokens; r = Math.max(last.prompt_tokens - c, 0); ans = last.tokens; }
  const used = c + r + ans, f = ctx ? Math.min(1, used / ctx) : 0;
  $('fill').textContent = Math.round(100 * f) + '%'; $('fillsub').textContent = kfmt(used) + ' / ' + kfmt(ctx);
  $('l-c').textContent = fmt(c); $('l-r').textContent = fmt(r); $('l-a').textContent = fmt(ans); $('l-f').textContent = kfmt(Math.max(ctx - used, 0)).toLowerCase();
  const x1 = ctx ? c / ctx : 0, x2 = ctx ? (c + r) / ctx : 0;
  arc($('arc0'), 0, 1, 'var(--soft)'); arc($('arc1'), 0, Math.min(1, x1), 'var(--green)'); arc($('arc2'), Math.min(1, x1), Math.min(1, x2), 'var(--dgreen)'); arc($('arc3'), Math.min(1, x2), f, 'var(--blue)');
  const tb = $('rows'); tb.textContent = '';
  if (!s.recent.length) { const tr = document.createElement('tr'); td(tr, 'No requests yet', 'none'); tr.firstChild.colSpan = 8; tb.appendChild(tr); }
  for (const q of s.recent) { const tr = document.createElement('tr');
    td(tr, new Date(q.at * 1000).toLocaleTimeString('en-GB')); td(tr, q.error ? q.error : (q.finish === 'length' ? 'length' : 'done'), q.error ? 'err' : 'okc');
    td(tr, fmt(q.prompt_tokens)); td(tr, fmt(q.cached_tokens)); td(tr, fmt(q.tokens)); td(tr, q.prompt_per_second ? fmt(Math.round(q.prompt_per_second)) : '\\u2013');
    td(tr, q.tokens_per_second ? q.tokens_per_second.toFixed(1) : '\\u2013'); td(tr, q.seconds.toFixed(1) + ' s'); tb.appendChild(tr); }
}
tick(); setInterval(tick, 500);
</script></body></html>
"""
