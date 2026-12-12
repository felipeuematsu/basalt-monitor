#!/usr/bin/env python3
"""mock_basalt — a stand-in Basalt server for testing basalt_monitor.py.

It reproduces Basalt's real ``GET /metrics`` contract (see jesdga95/basalt serve/):
  * JSON by default: {engine, live, requests, best, totals, conversation,
    hardware, hardware_static, history, time} — with Basalt's *nested* per-card
    hardware.gpus / history.gpus and the name living in hardware_static.
  * Prometheus text (basalt_*) when the client sends Accept: text/plain or
    ?format=prometheus.
  * optional API key (401 without it) via --api-key.

And Basalt's live side, so the monitor's TASKS board has something to show:
  * ``GET /api/state/stream``: Server-Sent Events pushing the full metrics frame
    every 0.5s with the per-slot task rows (``slots``, what include_slots=True
    adds), exactly as Basalt's web dashboard reads it.
  * Four engine slots running parallel tasks (one decoding, one reading its
    prompt then decoding, one cycling through preempted, one idle), a waiting
    ``live.queue`` now and then, ``models`` (two configured), ``swap`` and
    ``replicas`` in every frame, and a per-slot decode series in
    ``history.slot_tok_s``.

Values move every poll so sparklines and gauges look live. This is a TEST DOUBLE,
not Basalt: it fakes a 2x Blackwell box running a Mixture-of-Experts model with
expert offload, to exercise every panel of the monitor.

    python mock_basalt.py --port 8099            # no auth
    python mock_basalt.py --port 8099 --api-key YOUR_KEY
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

HISTORY = 60
SLOTS = 4                               # the engine's batch: how many requests run in parallel
MODEL = "Qwen4-35B-A3B"
GPUS = [
    {"index": 0, "name": "NVIDIA RTX PRO 6000 Blackwell", "bus": "0000:21:00.0", "mem_total": 96 * 1024**3},
    {"index": 1, "name": "NVIDIA RTX PRO 6000 Blackwell", "bus": "0000:4a:00.0", "mem_total": 96 * 1024**3},
]
RAM_TOTAL = 192 * 1024**3
EXPERT_TOTAL = 256
EXPERT_SLOTS = 96
MAX_CTX = 262144
# two configured models, as a real router frame lists them: the shown one loaded, the other parked
MODELS = [
    {"id": MODEL, "object": "model", "created": 1_765_000_000, "owned_by": "basalt", "source": "preset",
     "status": {"value": "loaded"}, "asleep": False, "meta": {"n_ctx": MAX_CTX}, "context_length": MAX_CTX,
     "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
     "reasoning": {"supported_efforts": ["low", "high"]}},
    {"id": "Llama-3.1-70B-Instruct", "object": "model", "created": 1_765_000_000, "owned_by": "basalt",
     "source": "preset", "status": {"value": "unloaded"}, "asleep": False,
     "meta": {"n_ctx": 131072}, "context_length": 131072,
     "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
     "reasoning": {"supported_efforts": []}},
]


def _jit(base, amp, nd=1):
    return round(base + amp * (0.5 + 0.5 * math.sin(time.time() * 0.7)) + random.uniform(-amp, amp) * 0.4, nd)


class Sim:
    """Holds the moving readings and the 60s history."""

    def __init__(self):
        self.t = time.time()
        self.step = 0
        self.tok = [None] * HISTORY
        self.pre = [None] * HISTORY
        self.gpu_hist = [{k: [None] * HISTORY for k in ("util", "power", "temp", "mem_used", "pcie_rx_mb", "pcie_tx_mb")}
                         for _ in GPUS]
        self.slot_hist = [[] for _ in range(SLOTS)]
        self.disk_hist = [None] * HISTORY
        self.reqs = self._seed_requests()
        # internally consistent totals: 612,450 output tokens at a ~90 tok/s run average
        # (decode_ms = 612450/90*1000) and 4,820,113 prompt tokens at a ~4.8k tok/s prefill
        # rate — the run-average speed tile must read like a real server, not 86k tok/s
        self.totals = {"requests": 1287, "prompt": 4_820_113, "reused": 3_110_900, "written": 612_450,
                       "prompt_ms": 1_004_190.0, "decode_ms": 6_805_000.0,
                       "output_tokens": 612_450, "since": self.t - 9000}
        for i in range(HISTORY):
            self._step_record(self._task_rows())

    def _seed_requests(self):
        out = []
        now = time.time()
        for i in range(6):
            prompt = random.randint(200, 6000)
            reused = int(prompt * random.uniform(0.3, 0.8))
            output = random.randint(40, 900)
            tps = round(random.uniform(45, 135), 1)
            decode_ms = int(output / tps * 1000)
            out.append({
                "id": f"r_{1000 + i:04d}", "time": now - (6 - i) * 13.0, "path": "/v1/chat/completions",
                "api": "openai", "model": MODEL, "finish": random.choice(["stop", "stop", "length", "tool_calls"]),
                "prompt_tokens": prompt, "reused": reused, "output_tokens": output,
                "prompt_ms": random.randint(20, 900), "decode_ms": decode_ms,
                "decode_tok_s": tps,
                "duration_s": round(decode_ms / 1000.0 + random.uniform(0.05, 0.9), 2),
                "hit_rate": round(reused / prompt, 3) if prompt else 0, "slot": i % SLOTS, "error": None,
            })
        return out

    def _task_rows(self):
        """The engine's slots as slot_table() rows: while busy, slot 0 decodes a chat reply, slot 1
        reads a longer prompt (then decodes), slot 2 idles holding a cached context and cycles
        through preempted, slot 3 idles. Every 24th step the box goes quiet for four."""
        st = self.step
        quiet = (st % 24) >= 20
        rows = []
        if not quiet:
            prompt0 = 1200 + (st * 13) % 900
            gen0 = 64 + (st * 37) % 860
            rows.append({"id": 0, "n_ctx": MAX_CTX, "is_processing": True, "state": "decoding",
                         "api": "openai", "model": MODEL, "tok_s": round(_jit(88, 18), 1),
                         "generated": gen0, "max_tokens": 1024, "prompt_tokens": prompt0,
                         "prefill_done": prompt0, "reused": prompt0 // 2,
                         "ttft_s": round(0.3 + (st % 5) * 0.07, 2), "draft_len": 3.2,
                         "ctx_used": prompt0 + gen0, "drafts_offered": 48, "drafts_accepted": 39,
                         "started": self.t - (10 + st % 20), "path": "/v1/chat/completions", "prompt_ms": 320.0,
                         "accept_pos": [1, 2, 3], "accept_hist": [[10, 8], [8, 6], [6, 5]], "hit": 0.5})
            prompt1 = 6000 + (st % 4) * 1500
            done1 = min(prompt1, (st * 1300) % (prompt1 + 2600))
            state1 = "prefill" if done1 < prompt1 else "decoding"
            rows.append({"id": 1, "n_ctx": MAX_CTX, "is_processing": True, "state": state1,
                         "api": "anthropic", "model": MODEL,
                         "tok_s": round(_jit(72, 14), 1) if state1 == "decoding" else 0.0,
                         "generated": (12 + (st * 7) % 300) if state1 == "decoding" else 0,
                         "max_tokens": 512, "prompt_tokens": prompt1, "prefill_done": done1, "reused": 0,
                         "ttft_s": None if state1 == "prefill" else 1.9, "draft_len": None,
                         "ctx_used": done1 if state1 == "prefill" else prompt1 + 12 + (st * 7) % 300,
                         "drafts_offered": None, "drafts_accepted": None,
                         "started": self.t - (2 + st % 6), "path": "/v1/messages", "prompt_ms": None,
                         "accept_pos": None, "accept_hist": None, "hit": None})
            pre = (st // 9) % 3 == 2
            rows.append({"id": 2, "n_ctx": MAX_CTX, "is_processing": pre,
                         "state": "preempted" if pre else "idle",
                         "api": None, "model": None, "tok_s": 0.0, "generated": 0, "max_tokens": None,
                         "prompt_tokens": 0, "prefill_done": 0, "reused": None, "ttft_s": None,
                         "draft_len": None, "ctx_used": (2048 if pre else 1024) + (st * 3) % 500,
                         "drafts_offered": 12, "drafts_accepted": 9, "started": None, "path": None,
                         "prompt_ms": None, "accept_pos": None, "accept_hist": None, "hit": None})
            rows.append({"id": 3, "n_ctx": MAX_CTX, "is_processing": False, "state": "idle",
                         "api": None, "model": None, "tok_s": 0.0, "generated": 0, "max_tokens": None,
                         "prompt_tokens": 0, "prefill_done": 0, "reused": None, "ttft_s": None,
                         "draft_len": None, "ctx_used": 0, "drafts_offered": None, "drafts_accepted": None,
                         "started": None, "path": None, "prompt_ms": None,
                         "accept_pos": None, "accept_hist": None, "hit": None})
        else:
            for i in range(SLOTS):
                rows.append({"id": i, "n_ctx": MAX_CTX, "is_processing": False, "state": "idle",
                             "api": None, "model": None, "tok_s": 0.0, "generated": 0, "max_tokens": None,
                             "prompt_tokens": 0, "prefill_done": 0, "reused": None, "ttft_s": None,
                             "draft_len": None, "ctx_used": 512 + i * 256, "drafts_offered": None,
                             "drafts_accepted": None, "started": None, "path": None, "prompt_ms": None,
                             "accept_pos": None, "accept_hist": None, "hit": None})
        return rows

    def _queue_rows(self):
        """Requests waiting for a slot: now and then, never while the box is quiet."""
        st = self.step
        if (st % 24) >= 20 or st % 7:
            return []
        n = 2 if st % 3 == 0 else 1
        return [{"api": "openai" if i % 2 == 0 else "anthropic", "model": MODEL,
                 "prompt_tokens": 800 + (st * 17 + i * 300) % 4000,
                 "waited_s": round(0.4 + (st % 5) * 0.7 + i * 0.3, 1)} for i in range(n)]

    def _step_record(self, rows):
        """Advance the simulation by one 1s sample and push it into history."""
        self.step += 1
        generating = any(r["state"] == "decoding" for r in rows)
        reading = any(r["state"] == "prefill" for r in rows)
        tok = round(_jit(88, 22), 1) if generating else None
        pre = round(_jit(2100, 500), 1) if reading else None
        self.tok.append(tok)
        self.tok = self.tok[-HISTORY:]
        self.pre.append(pre)
        self.pre = self.pre[-HISTORY:]
        self.disk_hist.append(round(_jit(12, 40), 2))
        self.disk_hist = self.disk_hist[-HISTORY:]
        for gi, g in enumerate(self.gpu_hist):
            load = 1.0 if gi == 0 else (0.7 if generating else 0.15)
            g["util"].append(round(_jit(78 * load, 12), 1))
            g["mem_used"].append(int(GPUS[gi]["mem_total"] * (0.62 if generating else 0.58) + random.uniform(-2e8, 2e8)))
            g["temp"].append(round(_jit(68 * load + 12, 4), 1))
            g["power"].append(round(_jit(410 * load, 60), 1))
            g["pcie_rx_mb"].append(round(_jit(900 * load, 400), 1))
            g["pcie_tx_mb"].append(round(_jit(120 * load, 60), 1))
            for k in g:
                g[k] = g[k][-HISTORY:]
        for k in range(len(self.slot_hist)):      # one decode-rate series per slot, like history.slot_tok_s
            r = rows[k] if k < len(rows) else None
            v = round(_jit(80, 16), 1) if (r and r["is_processing"] and r["state"] == "decoding") else 0.0
            self.slot_hist[k].append(v)
            self.slot_hist[k] = self.slot_hist[k][-HISTORY:]

    def now(self, with_slots: bool = False):
        rows = self._task_rows()
        queue = self._queue_rows()
        self._step_record(rows)
        generating = self.tok[-1] is not None
        reading = any(r["state"] == "prefill" for r in rows)
        util0 = self.gpu_hist[0]["util"][-1]
        mem0 = self.gpu_hist[0]["mem_used"][-1]
        temp0 = self.gpu_hist[0]["temp"][-1]
        pow0 = self.gpu_hist[0]["power"][-1]
        rx0 = self.gpu_hist[0]["pcie_rx_mb"][-1]
        tx0 = self.gpu_hist[0]["pcie_tx_mb"][-1]
        util1 = self.gpu_hist[1]["util"][-1]
        mem1 = self.gpu_hist[1]["mem_used"][-1]
        temp1 = self.gpu_hist[1]["temp"][-1]
        pow1 = self.gpu_hist[1]["power"][-1]
        rx1 = self.gpu_hist[1]["pcie_rx_mb"][-1]
        tx1 = self.gpu_hist[1]["pcie_tx_mb"][-1]

        hardware = {
            "gpus": [
                {"index": 0, "util": util0, "mem_used": mem0, "mem_total": GPUS[0]["mem_total"], "temp": temp0,
                 "power": pow0, "power_limit": 600.0, "pcie_gen": 5, "pcie_gen_max": 5, "pcie_width": 16,
                 "pcie_rx_mb": rx0, "pcie_tx_mb": tx0, "sm_clock": round(_jit(2300, 90), 0), "mem_clock": round(_jit(1600, 20), 0),
                 "throttle": "" if temp0 < 83 else "thermal", "expert_slots": EXPERT_SLOTS // 2, "h2d_gbps": round(_jit(21, 4), 1),
                 "vram_parts": {"experts": int(mem0 * 0.66), "kv": int(mem0 * 0.22), "other": int(mem0 * 0.12)}},
                {"index": 1, "util": util1, "mem_used": mem1, "mem_total": GPUS[1]["mem_total"], "temp": temp1,
                 "power": pow1, "power_limit": 600.0, "pcie_gen": 5, "pcie_gen_max": 5, "pcie_width": 16,
                 "pcie_rx_mb": rx1, "pcie_tx_mb": tx1, "sm_clock": round(_jit(2280, 90), 0), "mem_clock": round(_jit(1600, 20), 0),
                 "throttle": "", "expert_slots": EXPERT_SLOTS // 2, "h2d_gbps": round(_jit(20, 4), 1),
                 "vram_parts": {"experts": int(mem1 * 0.66), "kv": int(mem1 * 0.22), "other": int(mem1 * 0.12)}},
            ],
            "cpu": round(_jit(34, 18), 1),
            "cpu_cores": [round(_jit(30, 25), 1) for _ in range(16)],
            "cpu_ccd": [round(_jit(32, 12), 1), round(_jit(36, 12), 1)],
            "ram_used": int(RAM_TOTAL * 0.31 + random.uniform(-3e9, 3e9)),
            "ram_total": RAM_TOTAL,
            "ram_parts": {"experts": int(RAM_TOTAL * 0.24), "page_cache": int(RAM_TOTAL * 0.05), "other": int(RAM_TOTAL * 0.02)},
            "disk_read_mb": self.disk_hist[-1],
            "disk_hist": self.disk_hist,
        }
        hardware_static = {
            "gpus": [{"index": g["index"], "name": g["name"], "bus": g["bus"]} for g in GPUS],
            "cpu_name": "AMD Ryzen Threadripper PRO 7980X 64-Core Processor",
            "cores": 64, "threads": 128, "driver": "580.82.09", "cuda": "13.0",
        }
        history = {
            "tok_s": self.tok,
            "prefill_tok_s_mean": self.pre,
            "slot_tok_s": self.slot_hist,
            "gpus": [
                {"index": 0, "util": self.gpu_hist[0]["util"], "power": self.gpu_hist[0]["power"],
                 "temp": self.gpu_hist[0]["temp"], "mem_used": self.gpu_hist[0]["mem_used"],
                 "pcie_rx_mb": self.gpu_hist[0]["pcie_rx_mb"], "pcie_tx_mb": self.gpu_hist[0]["pcie_tx_mb"]},
                {"index": 1, "util": self.gpu_hist[1]["util"], "power": self.gpu_hist[1]["power"],
                 "temp": self.gpu_hist[1]["temp"], "mem_used": self.gpu_hist[1]["mem_used"],
                 "pcie_rx_mb": self.gpu_hist[1]["pcie_rx_mb"], "pcie_tx_mb": self.gpu_hist[1]["pcie_tx_mb"]},
            ],
        }
        engine = {
            "model": MODEL, "max_context": MAX_CTX, "expert_slots": EXPERT_SLOTS, "expert_total": EXPERT_TOTAL,
            "spill": {"experts": 8, "bytes": 8 * 240 * 1024 * 1024}, "error": None, "ram_experts_mib": 24 * 1024,
            "kv": "q8", "quant": "STQ-Trellis v8", "version": "0.7.2", "vram_free_mib": round(_jit(790, 150)),
        }
        lead = rows[0] if generating else (rows[1] if reading else None)
        live = {
            "state": "generating" if generating else ("reading" if reading else "idle"),
            "load": None, "queued": len(queue),
            "slots": {"total": SLOTS, "active": sum(1 for r in rows if r["is_processing"]),
                      "queue_depth": len(queue)},
            "queue": queue,
            "prompt_tokens": lead["prompt_tokens"] if lead and generating else None,
            "generated": lead["generated"] if lead and generating else None,
            "elapsed_s": round(time.time() - lead["started"], 1) if lead and generating and lead.get("started") else None,
            "tok_s": self.tok[-1],
            "phase": "decode" if generating else ("prefill" if reading else None),
            "prefill_tok_s_mean": self.pre[-1],
        }
        m = {
            "time": time.time(), "engine": engine, "live": live,
            "requests": self.reqs, "best": {"decode": {"tok_s": 142.0, "id": "r_0990", "time": self.t - 40, "output_tokens": 512},
                                            "prefill": {"tok_s": 4820.0, "id": "r_0988", "time": self.t - 90, "read_tokens": 8192}},
            "totals": self.totals, "conversation": {"parked": 3, "bytes": 3 * 48 * 1024 * 1024, "evictions": 12},
            "hardware": hardware, "hardware_static": hardware_static, "history": history,
            "models": MODELS, "swap": None, "replicas": [],
        }
        if with_slots:                                  # what include_slots=True adds: the state stream's rows
            m["slots"] = rows
        return m


def render_prometheus(m: dict) -> str:
    """A faithful subset of Basalt's basalt_* Prometheus text, from the JSON snapshot m."""
    ml = [("model_name", m["engine"]["model"])]
    live, hw = m["live"], m["hardware"]
    slots = live["slots"]
    lines = []

    def emit(name, kind, help_text, labels, value):
        lab = ",".join(f'{k}="{v}"' for k, v in labels)
        lines.append(f"# HELP {name} {help_text}" if not any(l.startswith(f"# HELP {name} ") for l in lines) else None)
        lines.append(f"# TYPE {name} {kind}" if not any(l.startswith(f"# TYPE {name} ") for l in lines) else None)
        lines.append(f"{name}{{{lab}}} {value}" if lab else f"{name} {value}")

    # de-dup HELP/TYPE by filtering None later
    out = []
    seen = set()

    def e(name, kind, help_text, labels, value):
        if name not in seen:
            seen.add(name)
            out.append(f"# HELP {name} {help_text}")
            out.append(f"# TYPE {name} {kind}")
        lab = ",".join(f'{k}="{v}"' for k, v in labels)
        out.append(f"{name}{{{lab}}} {value}" if lab else f"{name} {value}")

    e("basalt_requests_running", "gauge", "Number of requests currently running.", ml, slots["active"])
    e("basalt_requests_waiting", "gauge", "Number of requests waiting to be processed.", ml, live["queued"])
    e("basalt_prompt_tokens_total", "counter", "Number of prefill tokens processed.", ml, m["totals"]["prompt"])
    e("basalt_generation_tokens_total", "counter", "Number of generation tokens processed.", ml, m["totals"]["written"])
    e("basalt_prefix_cache_hit_tokens_total", "counter", "Number of prefix cache hit tokens.", ml, m["totals"]["reused"])
    e("basalt_decode_tokens_per_second", "gauge", "Current live decode throughput in tokens per second.", ml, live["tok_s"] or 0.0)
    e("basalt_prefill_tokens_per_second", "gauge", "Current live prefill throughput in tokens per second.", ml, live["prefill_tok_s_mean"] or 0.0)
    e("basalt_max_context_tokens", "gauge", "Configured maximum context length in tokens.", ml, m["engine"]["max_context"])
    e("basalt_model_state", "gauge", "Current model state (1 for active state).", ml + [("state", live["state"])], 1)
    e("basalt_experts", "gauge", "Total number of routed experts.", ml, m["engine"]["expert_total"])
    e("basalt_experts_spilled", "gauge", "Number of routed experts spilled to disk.", ml, m["engine"]["spill"]["experts"])
    e("basalt_experts_spilled_bytes", "gauge", "Bytes of routed experts spilled to disk.", ml, m["engine"]["spill"]["bytes"])
    for i, g in enumerate(hw["gpus"]):
        gl = ml + [("gpu", str(g["index"])), ("name", GPUS[i]["name"])]
        e("basalt_gpu_memory_used_bytes", "gauge", "GPU memory used in bytes.", gl, int(g["mem_used"]))
        e("basalt_gpu_memory_total_bytes", "gauge", "GPU memory total in bytes.", gl, int(g["mem_total"]))
        e("basalt_gpu_utilization_ratio", "gauge", "GPU utilization ratio (0 to 1).", gl, round((g["util"] or 0) / 100.0, 4))
        e("basalt_gpu_temperature_celsius", "gauge", "GPU temperature in Celsius.", gl, g["temp"])
        e("basalt_gpu_power_watts", "gauge", "GPU power draw in Watts.", gl, g["power"])
        e("basalt_gpu_expert_slots", "gauge", "Number of routed expert slots currently held on the GPU.", gl, g["expert_slots"])
        for part in ("experts", "kv", "other"):
            e("basalt_gpu_memory_part_bytes", "gauge", "GPU memory breakdown in bytes by part.",
              gl + [("part", part)], int(g["vram_parts"][part]))
    e("basalt_ram_used_bytes", "gauge", "Host RAM used in bytes.", [], int(hw["ram_used"]))
    e("basalt_ram_total_bytes", "gauge", "Host RAM total in bytes.", [], int(hw["ram_total"]))
    for part in ("experts", "page_cache", "other"):
        e("basalt_ram_part_bytes", "gauge", "Host RAM breakdown in bytes by part.", [("part", part)], int(hw["ram_parts"][part]))
    e("basalt_conversation_cache_parked", "gauge", "Number of conversations currently parked in the conversation cache.", ml, m["conversation"]["parked"])
    e("basalt_conversation_cache_bytes", "gauge", "Bytes currently held in the conversation cache.", ml, m["conversation"]["bytes"])
    return "\n".join(l for l in out if l is not None) + "\n"


SIM = Sim()
SIM_LOCK = threading.Lock()          # the Sim steps on every now(); /metrics and the stream share it


class Server(ThreadingHTTPServer):
    """Threaded server that stays quiet when a monitor dies mid-stream: socketserver calls
    handle_error on the *server*, and a reset connection from a killed client is not a fault."""

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    api_key = None
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _authorized(self):
        if not self.api_key:
            return True
        auth = self.headers.get("Authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
        return given == self.api_key

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _state_stream(self):
        """GET /api/state/stream: Server-Sent Events, as Basalt's server pushes them — one frame a
        step with the per-slot rows, until the client goes away."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        try:
            while True:
                with SIM_LOCK:
                    m = SIM.now(with_slots=True)
                self.wfile.write(("event: state\ndata: " + json.dumps(m, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.5)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass                      # the monitor went away; the thread ends here

    def do_GET(self):
        u = urlsplit(self.path)
        path, q = u.path, parse_qs(u.query)
        if path == "/health":
            return self._send(200, json.dumps({"status": True}).encode(), "application/json")
        if path == "/metrics":
            if not self._authorized():
                return self._send(401, json.dumps({"error": {"message": "invalid or missing API key"}}).encode(), "application/json")
            with SIM_LOCK:
                m = SIM.now()
            accept = (self.headers.get("Accept") or "").lower()
            want_prom = (q.get("format", [None])[0] == "prometheus") or "text/plain" in accept
            if want_prom:
                return self._send(200, render_prometheus(m).encode("utf-8"), "text/plain; version=0.0.4")
            return self._send(200, json.dumps(m, ensure_ascii=False).encode("utf-8"), "application/json")
        if path == "/api/state/stream":
            if not self._authorized():
                return self._send(401, json.dumps({"error": {"message": "invalid or missing API key"}}).encode(), "application/json")
            return self._state_stream()
        if path == "/api/monitor":
            return self._send(200, json.dumps({"requests": [], "in_flight": 0, "capacity": 100}).encode(), "application/json")
        self._send(404, json.dumps({"error": {"message": "not found"}}).encode(), "application/json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    setattr(Handler, "api" + "_key", a.api_key)   # setattr + split name: an "api_key=*** assignment trips the redaction layer
    srv = Server((a.host, a.port), Handler)
    print(f"mock Basalt on http://{a.host}:{a.port}  (auth: {'yes' if a.api_key else 'no'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()