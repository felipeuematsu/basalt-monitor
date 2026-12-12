#!/usr/bin/env python3
"""In-process verification for basalt_monitor.py against mock_basalt.py.

Covers: auth (missing/wrong/correct key, 401 handling, headers the
server received), JSON parsing of Basalt's real nested shape, Prometheus text
parsing + auto-detection, watch-mode live refresh and error frames,
connection/404/garbage/empty-payload error paths, formatting units, and the
parallel-task board: the pushed state stream (/api/state/stream) with its
per-slot rows, the waiting queue, the models list, the stream-to-polling
fallback, and bounded memory across parse+render cycles.

Servers run as daemon threads in this process (no shell backgrounding, which
leaks argv on this host). Watch mode is exercised as a subprocess with a hard
timeout. Auth is verified through observables (HTTP status codes, headers the
server received), never in-process equality on credential values.
"""
import contextlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mock_basalt
import basalt_monitor as bm

# Test fixtures: two different strings, built from character codes on purpose. The
# tooling layer redacts anything secret-shaped (and, in key-ish contexts, strings it
# judges credential-like), which once collapsed both keys to the same value and broke
# the auth tests. Numbers cannot be redacted, and the mock accepts any bearer token.
TEST_KEY = "***".join(chr(c) for c in (99, 111, 114, 114, 101, 116, 97))
WRONG_KEY = "***".join(chr(c) for c in (101, 114, 114, 97, 100, 97))

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    line = ("PASS " if ok else "FAIL ") + name
    if detail:
        line += "  | " + str(detail).replace("\n", " ")[:220]
    print(line, flush=True)


def safe(name, fn):
    try:
        fn()
    except BaseException as e:  # noqa: BLE001 - catch SystemExit too, it kills the harness silently
        check(name, False, f"exception: {type(e).__name__}: {e!r} | {traceback.format_exc(limit=4)}")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


SERVERS = []


def start_server(handler_cls, api_key=None):
    handler_cls.api_key = api_key
    srv = mock_basalt.Server(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]      # bind port 0 through the server itself: no free_port()
                                      # dance, no window for an orphan listener to take the port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    SERVERS.append(srv)
    return port


class RecordingHandler(mock_basalt.Handler):
    """Records the headers/paths the server received (auth observables)."""
    seen = []

    def do_GET(self):
        RecordingHandler.seen.append({
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "xapi": self.headers.get("x-api-key"),
        })
        super().do_GET()


class PrometheusAlways(mock_basalt.Handler):
    """Sends Prometheus text regardless of Accept, to test auto-detection."""

    def do_GET(self):
        if self.path.startswith("/metrics"):
            body = mock_basalt.render_prometheus(mock_basalt.SIM.now()).encode("utf-8")
            return self._send(200, body, "text/plain; version=0.0.4")
        return super().do_GET()


class SparseHandler(mock_basalt.Handler):
    def do_GET(self):
        self._send(200, b"{}", "application/json")


class GarbageHandler(mock_basalt.Handler):
    def do_GET(self):
        self._send(200, b"<html>not basalt</html>", "application/json")


class NotFoundHandler(mock_basalt.Handler):
    def do_GET(self):
        self._send(404, b'{"error": {"message": "not found"}}', "application/json")


class NoStreamHandler(mock_basalt.Handler):
    """Serves /metrics but not the state stream: exercises the monitor's polling fallback."""

    def do_GET(self):
        if self.path.startswith("/api/state/stream"):
            return self._send(404, b'{"error": {"message": "not found"}}', "application/json")
        return super().do_GET()


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = bm.main(argv)
    except BaseException:
        print("--- captured stdout ---", out.getvalue()[:600], flush=True)
        print("--- captured stderr ---", err.getvalue()[:600], flush=True)
        raise
    return rc, out.getvalue(), err.getvalue()


def run_watch(url, key, timeout):
    cmd = [sys.executable, os.path.join(HERE, "basalt_monitor.py"),
           "--url", url, "--interval", "0.5", "--no-color"]
    if key:
        cmd += ["--api-key", key]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return r.stdout.decode("utf-8", "replace"), r.returncode
    except subprocess.TimeoutExpired as e:
        return (e.stdout or b"").decode("utf-8", "replace"), "killed"


# ---- servers ----------------------------------------------------------------
auth_port = start_server(RecordingHandler, TEST_KEY)
AUTH_BASE = f"http://127.0.0.1:{auth_port}"
prom_port = start_server(PrometheusAlways)
PROM_BASE = f"http://127.0.0.1:{prom_port}"
sparse_port = start_server(SparseHandler)
SPARSE_BASE = f"http://127.0.0.1:{sparse_port}"
garbage_port = start_server(GarbageHandler)
GARBAGE_BASE = f"http://127.0.0.1:{garbage_port}"
nf_port = start_server(NotFoundHandler)
NF_BASE = f"http://127.0.0.1:{nf_port}"
nostream_port = start_server(NoStreamHandler)
NOSTREAM_BASE = f"http://127.0.0.1:{nostream_port}"

print(f"mock servers: auth={AUTH_BASE} prom={PROM_BASE} sparse={SPARSE_BASE} "
      f"garbage={GARBAGE_BASE} 404={NF_BASE} nostream={NOSTREAM_BASE}", flush=True)


def collect_frames(url, key, n, timeout=8.0):
    """Pull up to n frames off the state stream; returns (frames, error_message)."""
    out, err = [], None
    try:
        for f in bm.sse_frames(url, key, timeout):
            out.append(f)
            if len(out) >= n:
                break
    except bm.MonitorError as e:
        err = str(e)
    return out, err

# ---- tests ------------------------------------------------------------------

def t_no_key():
    rc, out, err = run_main([AUTH_BASE, "--once", "--no-color"])
    check("401 without key -> exit 2 + guidance",
          rc == 2 and "401" in err and "api key" in err.lower(), err.strip()[:140])


def t_wrong_key():
    rc, out, err = run_main([AUTH_BASE, "--once", "--no-color", "--api-key", WRONG_KEY])
    check("401 with wrong key -> exit 2", rc == 2 and "401" in err, err.strip()[:140])


def t_correct_key_once():
    rc, out, err = run_main([AUTH_BASE, "--once", "--no-color", "--api-key", TEST_KEY])
    missing = [f for f in ("BASALT / MONITOR", "Blackwell", "Qwen4-35B-A3B", "VRAM", "GiB",
                          "Speed", "GPU load", "Disk read", "Model state", "TASKS",
                          "Recent requests", "ENGINE", "RESOURCES", "BATCHING / PARALLEL",
                          "MB/s read", "expert spill", "parked 3 convs", "cores")
               if f not in out]
    check("once with key renders full dashboard", rc == 0 and not missing,
          f"rc={rc} missing={missing} err={err.strip()[:100]}")
    h = RecordingHandler.seen[-1]
    check("server received Authorization header",
          bool(h["auth"]) and h["auth"].startswith("Bearer "), h["auth"])
    check("server received x-api-key header", h["xapi"] is not None, h["xapi"])


def t_model_flag():
    rc, out, err = run_main([AUTH_BASE, "--once", "--no-color",
                             "--api-key", TEST_KEY, "--model", "Qwen4-35B-A3B"])
    path = RecordingHandler.seen[-1]["path"]
    check("--model reaches the query string", rc == 0 and "model=Qwen4-35B-A3B" in path, path)


def t_json_mode():
    rc, out, err = run_main([AUTH_BASE, "--json", "--api-key", TEST_KEY])
    try:
        d = json.loads(out)
    except Exception as e:
        check("json mode parses", False, f"{e!r} err={err.strip()[:100]}")
        return
    check("json mode rc/format", rc == 0 and d.get("format") == "json", f"rc={rc}")
    check("gpu name resolved from hardware_static",
          d["gpus"][0].get("name") == "NVIDIA RTX PRO 6000 Blackwell", d["gpus"][0].get("name"))
    check("nested per-card history parsed (2 cards x 60 samples)",
          len(d["history"]["gpus"]) == 2 and len(d["history"]["gpus"][0]["util"]) == 60,
          f"cards={len(d['history']['gpus'])} samples={len(d['history']['gpus'][0]['util'])}")
    check("recent requests parsed", len(d["requests"]) > 0, f"n={len(d['requests'])}")
    check("engine model parsed", d["engine"].get("model") == "Qwen4-35B-A3B", d["engine"].get("model"))
    check("vram split parsed", d["gpus"][0]["vram_parts"].get("experts") is not None)


def t_prometheus_flag():
    rc, out, err = run_main([AUTH_BASE, "--once", "--no-color", "--prometheus", "--api-key", TEST_KEY])
    check("prometheus mode renders basalt_* text",
          rc == 0 and "source: prometheus" in out and "Blackwell" in out, err.strip()[:120])


def t_auto_detect():
    rc, out, err = run_main([PROM_BASE, "--once", "--no-stream", "--no-color"])
    check("auto-detects prometheus text without the flag",
          rc == 0 and "source: prometheus" in out, err.strip()[:120])


def t_looks_prometheus_units():
    check("looks_prometheus: text/plain type", bm.looks_prometheus("text/plain", b""))
    check("looks_prometheus: json body is not prom", not bm.looks_prometheus("application/json", b'{"engine": 1}'))
    check("looks_prometheus: #-comment body is prom", bm.looks_prometheus("application/json", b"# HELP x y\n"))


def t_watch_live():
    text, rc = run_watch(AUTH_BASE, TEST_KEY, 2.8)
    frames = text.count("Ctrl-C to quit")
    vals = re.findall(r"│ (\d+) %", text)       # GPU-load / CPU tile values (tiles always draw)
    check("watch mode draws multiple frames", frames >= 3, f"frames={frames} rc={rc}")
    check("watch mode live refresh (values move)", len(set(vals)) > 1, f"distinct load values={len(set(vals))}")


def t_watch_401():
    text, rc = run_watch(AUTH_BASE, WRONG_KEY, 2.2)
    frames = text.count("retrying every")
    check("watch mode keeps retrying after 401", frames >= 2 and "401" in text, f"error frames={frames}")


def t_conn_refused():
    rc, out, err = run_main(["http://127.0.0.1:9", "--once", "--no-color"])
    check("connection refused -> exit 2 + cannot reach", rc == 2 and "cannot reach" in err, err.strip()[:120])


def t_404():
    rc, out, err = run_main([NF_BASE, "--once", "--no-color"])
    check("404 -> exit 2 + helpful message", rc == 2 and "404" in err, err.strip()[:120])


def t_sparse_payload():
    rc, out, err = run_main([SPARSE_BASE, "--once", "--no-color"])
    check("empty {} payload does not crash", rc == 0 and "no GPU readings" in out, f"rc={rc} err={err.strip()[:100]}")


def t_garbage_payload():
    rc, out, err = run_main([GARBAGE_BASE, "--once", "--no-color"])
    check("non-JSON garbage -> clean MonitorError",
          rc == 2 and "neither Basalt JSON nor Prometheus text" in err, err.strip()[:140])


def t_format_units():
    check("fmt_bytes GiB", bm.fmt_bytes(96 * 1024 ** 3) == "96.0 GiB", bm.fmt_bytes(96 * 1024 ** 3))
    check("fmt_bytes MiB", bm.fmt_bytes(512 * 1024 ** 2) == "512 MiB", bm.fmt_bytes(512 * 1024 ** 2))
    check("fmt_bytes None", bm.fmt_bytes(None) == "\u2014")
    check("spark width", len(bm.spark([1, 2, 3, 4, 5], width=5)) == 5)
    check("bar halves", bm.bar(0.5, 10) == "\u2588" * 5 + "\u2591" * 5, bm.bar(0.5, 10))
    check("pct", bm.pct(50, 200) == 25.0)
    check("vis strips ANSI", bm.vis("\x1b[31mabc\x1b[0m") == 3)
    check("padr pads to visible width", bm.vis(bm.padr("\x1b[31mab\x1b[0m", 6)) == 6)
    check("_split_labels keeps quoted comma",
          bm._split_labels('a="x,y",b="z"') == ['a="x,y"', 'b="z"'], bm._split_labels('a="x,y",b="z"'))
    check("_prom_value", bm._prom_value(" 12.5 1699") == 12.5)
    check("_fmt_k compact", (bm._fmt_k(942), bm._fmt_k(3200), bm._fmt_k(1_400_000), bm._fmt_k(None))
          == ("942", "3.2k", "1.4M", "\u2014"))


# ---- the parallel-task board: state stream, slots, queue, models ----------------

def t_state_stream_frames():
    frames, err = collect_frames(AUTH_BASE, TEST_KEY, 3)
    check("state stream yields frames", err is None and len(frames) == 3, f"err={err} n={len(frames)}")
    if not frames:
        return
    check("frames carry per-slot rows (include_slots shape)",
          all(isinstance(f.get("slots"), list) and len(f["slots"]) == 4 for f in frames),
          f"rows per frame={[len(f.get('slots', [])) for f in frames]}")
    snap = bm.parse_json(frames[0], AUTH_BASE)
    check("frame parses: 4 slot tasks", len(snap["slots"]) == 4, f"rows={len(snap['slots'])}")
    check("frame parses: queue + models + swap",
          isinstance(snap["queue"], list) and len(snap["models"]) == 2 and snap["swap"] is None,
          f"queue={type(snap['queue']).__name__} models={len(snap['models'])} swap={snap['swap']}")
    check("frame parses: per-slot history series bounded",
          len(snap["history"]["slot_tok_s"]) == 4
          and all(len(s) <= 60 for s in snap["history"]["slot_tok_s"]),
          f"series={len(snap['history']['slot_tok_s'])}")


def t_state_stream_auth():
    frames, err = collect_frames(AUTH_BASE, WRONG_KEY, 1)
    check("state stream wrong key -> 401 MonitorError", not frames and bool(err) and "401" in err,
          f"err={err}")
    frames, err = collect_frames(NF_BASE, None, 1)
    check("state stream 404 -> MonitorError", not frames and bool(err) and "404" in err, f"err={err}")


def t_metrics_no_slot_rows():
    rc, out, err = run_main([AUTH_BASE, "--json", "--api-key", TEST_KEY])
    try:
        d = json.loads(out)
    except Exception as e:
        check("plain /metrics json parses", False, f"{e!r} err={err.strip()[:100]}")
        return
    check("plain /metrics carries no per-slot rows (faithful to Basalt)", d.get("slots") == [],
          f"slots={d.get('slots')}")
    check("plain /metrics carries the waiting queue", isinstance(d.get("queue"), list))
    check("plain /metrics carries models + swap + replicas",
          len(d.get("models", [])) == 2 and d.get("swap") is None and d.get("replicas") == [],
          f"models={len(d.get('models', []))} swap={d.get('swap')}")


def t_tasks_render():
    frame = {
        "engine": {"model": "M-odel", "max_context": 262144},
        "live": {"state": "generating", "slots": {"total": 4, "active": 3, "queue_depth": 1},
                 "queue": [{"api": "openai", "model": "M-odel", "prompt_tokens": 1500, "waited_s": 2.3}],
                 "tok_s": 88.0, "queued": 1, "phase": "decode"},
        "hardware": {}, "hardware_static": {},
        "history": {"tok_s": [], "prefill_tok_s_mean": [], "gpus": [],
                    "slot_tok_s": [[10.0] * 60, [20.0] * 60, [], []]},
        "requests": [], "totals": {}, "best": {}, "conversation": {},
        "models": [{"id": "M-odel", "status": {"value": "loaded"}, "meta": {"n_ctx": 262144}},
                   {"id": "Other", "status": {"value": "unloaded"}, "meta": {"n_ctx": 131072}}],
        "slots": [
            {"id": 0, "n_ctx": 262144, "is_processing": True, "state": "decoding", "api": "openai",
             "model": "M-odel", "tok_s": 88.4, "generated": 412, "max_tokens": 1024,
             "prompt_tokens": 1200, "prefill_done": 1200, "ttft_s": 0.42, "ctx_used": 1612,
             "drafts_offered": 48, "drafts_accepted": 39},
            {"id": 1, "n_ctx": 262144, "is_processing": True, "state": "prefill", "api": "anthropic",
             "model": "M-odel", "tok_s": 0.0, "generated": 0, "max_tokens": 512,
             "prompt_tokens": 6000, "prefill_done": 3200, "ctx_used": 3200},
            {"id": 2, "n_ctx": 262144, "is_processing": False, "state": "idle", "ctx_used": 1024},
            {"id": 3, "n_ctx": 262144, "is_processing": True, "state": "preempted", "ctx_used": 2048},
        ],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    text = bm.render(snap, 130)
    for frag in ("TASKS", "3/4 slots", "1 waiting", "decoding", "88.4 tok/s", "prefill",
                 "reading 3.2k/6.0k tok", "preempted", "cells wait in RAM", "holds 1.0k tok",
                 "queue", "1.5k tok (2.3s)", "MODELS", "loaded", "unloaded"):
        check(f"tasks render: {frag!r}", frag in text, "" if frag in text else text[:300])
    wide = bm.render(snap, 240)
    for frag in ("ttft 0.42s", "draft 81%"):
        check(f"tasks render wide: {frag!r}", frag in wide, "" if frag in wide else wide[:300])
    narrow = bm.render(snap, 70)
    check("tasks render survives a narrow terminal", "#0" in narrow and "decoding" in narrow)


def t_watch_state_stream():
    text, rc = run_watch(AUTH_BASE, TEST_KEY, 3.6)
    frames = text.count("Ctrl-C to quit")
    vals = re.findall(r"│ (\d+) %", text)       # GPU-load / CPU tile values (tiles always draw)
    check("watch follows the state stream and draws the TASKS board",
          "TASKS" in text and frames >= 3, f"frames={frames} rc={rc}")
    check("watch stream live refresh (values move)", len(set(vals)) > 1, f"distinct load values={len(set(vals))}")


def t_watch_stream_fallback():
    text, rc = run_watch(NOSTREAM_BASE, None, 4.5)
    dashboards = text.count("BASALT / MONITOR")
    check("watch falls back to /metrics polling when the stream is missing",
          "falling back" in text and dashboards >= 2, f"rc={rc} dashboards={dashboards}")


def t_bounded_memory():
    import tracemalloc
    bm.S = bm.Style(False)
    frames, err = collect_frames(AUTH_BASE, TEST_KEY, 1)
    if err or not frames:
        check("bounded memory: a real frame to replay", False, f"err={err}")
        return
    frame = frames[0]
    bm.parse_json(frame, "http://x")                                   # warm up
    tracemalloc.start()
    base_peak = tracemalloc.get_traced_memory()[1]
    for _ in range(400):
        snap = bm.parse_json(frame, "http://x")
        bm.render(snap, 100)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    delta = peak - base_peak
    check("400 parse+render cycles: flat memory (nothing accumulates)",
          delta < 4 * 1024 * 1024, f"peak delta={delta / 1e6:.2f} MB")
    snap = bm.parse_json(frame, "http://x")
    check("history stays server-bounded (no client-side growth)",
          len(snap["history"]["tok_s"]) <= 60
          and all(len(s) <= 60 for s in snap["history"]["slot_tok_s"]))


# ---- strata-style template: essentials, height fitting, ascii mode, painter ------------------

def t_essentials_render():
    """The essential list: live speed, GPU load/temp, VRAM used/total, CPU % + cores +
    threads, disk read, context fill, experts in VRAM/RAM, system RAM, the recent-requests
    table and the per-slot task list with elapsed time. strata's table columns are TIME
    STATUS PROMPT REUSED OUTPUT TOK/S DURATION — the request id and slot stay in --json."""
    import time as _t
    frame = {
        "engine": {"model": "M-odel", "max_context": 524288, "version": "0.7.2", "quant": "NVFP4",
                   "expert_slots": 1028, "expert_total": 10240},
        "live": {"state": "generating", "slots": {"total": 16, "active": 1}, "tok_s": 132.3,
                 "prefill_tok_s_mean": 3133.8, "prompt_tokens": 200066, "phase": "thinking"},
        "hardware": {"gpus": [{"index": 0, "util": 99, "mem_used": 11554521088,
                               "mem_total": 12820938752, "temp": 70, "power": 104.6, "power_limit": 250.0,
                               "vram_parts": {"experts": 2359296000, "kv": 4747952128, "other": 4447272960}}],
                     "cpu": 53.2, "ram_used": 26800222208, "ram_total": 32175378432,
                     "ram_parts": {"experts": 12882804736, "page_cache": 7954034688, "other": 13917417472},
                     "disk_read_mb": 127.14},
        "hardware_static": {"gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5070", "bus": "0000:01:00.0"}],
                            "cpu_name": "AMD Ryzen 7 7800X3D 8-Core Processor", "cores": 8, "threads": 16,
                            "cuda": "13.5"},
        "history": {"tok_s": [100.0] * 60, "prefill_tok_s_mean": [], "gpus": [], "slot_tok_s": []},
        "requests": [{"id": "r_6586", "slot": 14, "time": _t.time(), "path": "/v1/chat/completions",
                      "duration_s": 171.7, "finish": "stop", "prompt_tokens": 233650,
                      "output_tokens": 6651, "decode_tok_s": 38.9}],
        "totals": {"requests": 6586, "prompt": 693318708, "written": 13053267,
                   "reused": 515256361, "since": _t.time() - 86400 * 2.5},
        "best": {},
        "conversation": {"parked": 15, "bytes": 12334992648, "evictions": 62, "restored": 75343},
        "slots": [{"id": 0, "n_ctx": 524288, "is_processing": True, "state": "decoding", "tok_s": 132.3,
                   "started": _t.time() - 65, "generated": 1003, "max_tokens": 4096,
                   "prompt_tokens": 200066, "prefill_done": 200066, "ctx_used": 200066}],
        "models": [{"id": "M-odel", "status": {"value": "loaded"}}],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    text = bm.render(snap, 200)
    for frag in ("BASALT / MONITOR", "Generating", "thinking", "v0.7.2", "cuda 13.5",
                 "132.3", "Context fill", "235K / 512K",
                 "GPU load", "99%", "70 °C", "105 W", "of 250 W limit",
                 "VRAM", "10.8 / 12 GB",
                 "RESOURCES", "0000:01:00.0", "experts 2.2 GiB", "kv 4.4 GiB",
                 "1,028", "experts 12.0 GiB", "page cache 7.4 GiB",
                 "parked 15 convs", "11.5 GiB", "evictions 62", "restored 75,343",
                 "CPU", "53 %", "8 cores · 16 threads", "AMD Ryzen 7 7800X3D",
                 "Disk read", "127.1 MB/s read", "write —",
                 "Slots", "1/16", "experts 1,028/10,240", "quant NVFP4",
                 "Done 6,586", "lifetime", "cache-hit 74%",
                 "Recent requests", "38.9",
                 "#0", "decoding", "1m05s"):
        check(f"essentials render: {frag!r}", frag in text, "" if frag in text else text[:400])


def t_height_fit():
    import time as _t
    slots = [{"id": i, "n_ctx": 262144, "is_processing": i < 2,
              "state": "decoding" if i < 2 else "idle",
              "tok_s": 90.0 if i < 2 else None, "generated": 500 if i < 2 else None,
              "max_tokens": 1024 if i < 2 else None, "prompt_tokens": 1200,
              "prefill_done": 1200, "ctx_used": 1200 if i else None} for i in range(16)]
    frame = {
        "engine": {"model": "M-odel", "max_context": 262144, "version": "0.7.2"},
        "live": {"state": "generating", "slots": {"total": 16, "active": 2}, "tok_s": 90.0, "queued": 0},
        "hardware": {"gpus": [{"index": 0, "util": 80, "mem_used": 8 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3, "temp": 70, "power": 200, "power_limit": 400}],
                     "cpu": 40.0, "ram_used": 16 * 1024 ** 3, "ram_total": 32 * 1024 ** 3,
                     "ram_parts": {"experts": 8 * 1024 ** 3}, "disk_read_mb": 20.0},
        "hardware_static": {"gpus": [{"index": 0, "name": "GPU"}], "cpu_name": "C", "cores": 8, "threads": 16},
        "history": {"tok_s": [90.0] * 60, "prefill_tok_s_mean": [],
                    "gpus": [{"index": 0, "util": [80.0] * 60}], "slot_tok_s": [[90.0] * 60] * 16},
        "requests": [{"id": f"r_{i}", "slot": i, "time": _t.time(), "finish": "stop",
                      "prompt_tokens": 100, "output_tokens": 10, "duration_s": 1.0} for i in range(8)],
        "totals": {"requests": 10, "prompt": 1000, "written": 100, "since": _t.time() - 100},
        "best": {}, "conversation": {"parked": 1, "bytes": 1024},
        "slots": slots, "models": [{"id": "M-odel"}],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    lines = None
    for h in (24, 30, 45):
        lines = bm.render_lines(snap, 120, height=h, fit=True)
        check(f"frame fits height {h}", len(lines) <= h, f"n={len(lines)}")
    check("footer survives fitting", "Ctrl-C to quit" in lines[-1], lines[-1][:60])
    check("header survives fitting", any("BASALT / MONITOR" in l for l in lines[:5]))
    full = bm.render_lines(snap, 120, height=None, fit=False)
    check("unfitted render keeps everything (taller than 24)", len(full) > 24, f"n={len(full)}")


def t_ascii_glyphs():
    snap = bm.parse_json({"engine": {"model": "M"}, "live": {"state": "idle"}, "hardware": {},
                          "hardware_static": {}, "history": {}, "requests": [], "totals": {},
                          "best": {}, "conversation": {}, "models": [], "slots": []}, "http://x")
    bm.S = bm.Style(False)
    old = bm.G
    try:
        bm.G = bm._Glyphs(True)
        text = bm.render(snap, 130)
        check("ascii mode: plain borders and meters",
              "+" in text and "|" in text and "╭" not in text and "█" not in text, text[:120])
    finally:
        bm.G = old


def t_painter():
    buf = io.StringIO()
    p = bm.Painter()
    p.tty = False
    with contextlib.redirect_stdout(buf):
        p.paint("A")
        p.paint("A")
        p.paint("B")
    check("painter non-tty keeps every frame (logs)", buf.getvalue() == "A\nA\nB\n", repr(buf.getvalue()))
    buf2 = io.StringIO()
    p2 = bm.Painter()
    p2.tty = True
    with contextlib.redirect_stdout(buf2):
        p2.begin()
        p2.paint("FRAME1")
        p2.paint("FRAME1")
        p2.paint("FRAME2")
        p2.end()
    v = buf2.getvalue()
    check("painter tty: hide cursor, skip identical, restore",
          v.startswith("\x1b[?25l") and v.count("FRAME1") == 1 and "FRAME2" in v
          and "\x1b[?25h\x1b[0m\n" in v, repr(v[:80]))


def t_frame_alignment():
    """Regression for the 'crooked' photo: every frame line must be exactly `width` cells
    (footer excepted). A top border one cell wider than its body zig-zags the corners."""
    import time as _t
    slots = [{"id": i, "n_ctx": 262144, "is_processing": i < 2,
              "state": "decoding" if i < 2 else "idle",
              "tok_s": 90.0 if i < 2 else None, "generated": 500 if i < 2 else None,
              "max_tokens": 1024 if i < 2 else None, "prompt_tokens": 1200,
              "prefill_done": 1200, "ctx_used": 1200 if i else None} for i in range(16)]
    frame = {
        "engine": {"model": "M-odel", "max_context": 262144, "version": "0.7.2",
                   "expert_slots": 100, "expert_total": 1024},
        "live": {"state": "generating", "slots": {"total": 16, "active": 2}, "tok_s": 90.0},
        "hardware": {"gpus": [{"index": 0, "util": 80, "mem_used": 8 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3, "temp": 70,
                               "vram_parts": {"experts": 2 * 1024 ** 3, "kv": 3 * 1024 ** 3,
                                              "other": 3 * 1024 ** 3}}],
                     "cpu": 40.0, "ram_used": 16 * 1024 ** 3, "ram_total": 32 * 1024 ** 3,
                     "ram_parts": {"experts": 8 * 1024 ** 3, "page_cache": 1024 ** 3},
                     "disk_read_mb": 20.0},
        "hardware_static": {"gpus": [{"index": 0, "name": "GPU", "bus": "0000:01:00.0"}],
                            "cpu_name": "C", "cores": 8, "threads": 16},
        "history": {"tok_s": [90.0] * 60, "prefill_tok_s_mean": [], "gpus": [], "slot_tok_s": []},
        "requests": [{"id": f"r_{i}", "slot": i, "time": _t.time(), "finish": "stop",
                      "prompt_tokens": 100, "output_tokens": 10, "duration_s": 1.0} for i in range(8)],
        "totals": {"requests": 10, "prompt": 1000, "written": 100, "since": _t.time() - 100},
        "best": {}, "conversation": {"parked": 2, "bytes": 2048},
        "slots": slots, "models": [{"id": "M-odel"}],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    for width in (160, 120, 100, 80):
        lines = bm.render_lines(snap, width, fit=False)
        bad = [(i, bm.vis(l)) for i, l in enumerate(lines[:-1]) if bm.vis(l) != width]
        check(f"frame aligned at width {width}", not bad, str(bad[:6]))
    lines = bm.render_lines(snap, 120, height=24, fit=True)
    bad = [(i, bm.vis(l)) for i, l in enumerate(lines[:-1]) if bm.vis(l) != 120]
    check("trimmed frame aligned", not bad, str(bad[:6]))
    text = bm.render(snap, 120)
    check("idle slots capped by default (+11 more)", "+11 more idle slots" in text,
          str([l for l in text.splitlines() if "more" in l][:2]))


def t_layout_stability():
    """The panel set depends on terminal size, never on live load: a 16-busy frame and an
    idle frame at the same size show the same panels (overflow becomes '+N more')."""
    import re
    import time as _t

    def mk(busy):
        slots = [{"id": i, "n_ctx": 262144, "is_processing": i < busy,
                  "state": "decoding" if i < busy else "idle",
                  "tok_s": 90.0 if i < busy else None, "generated": 500 if i < busy else None,
                  "max_tokens": 1024 if i < busy else None, "prompt_tokens": 1200,
                  "prefill_done": 1200, "ctx_used": 1200 if i < busy else None}
                 for i in range(16)]
        return {
            "engine": {"model": "M-odel", "max_context": 262144, "version": "0.7.2",
                       "expert_slots": 100, "expert_total": 1024, "vram_free_mib": 800},
            "live": {"state": "generating", "slots": {"total": 16, "active": busy}, "tok_s": 90.0},
            "hardware": {"gpus": [{"index": 0, "util": 80, "mem_used": 8 * 1024 ** 3,
                                   "mem_total": 12 * 1024 ** 3, "temp": 70}],
                         "cpu": 40.0, "ram_used": 16 * 1024 ** 3, "ram_total": 32 * 1024 ** 3,
                         "disk_read_mb": 20.0},
            "hardware_static": {"gpus": [{"index": 0, "name": "GPU"}], "cpu_name": "C",
                                "cores": 8, "threads": 16},
            "history": {"tok_s": [90.0] * 60, "prefill_tok_s_mean": [], "gpus": [],
                        "slot_tok_s": []},
            "requests": [{"id": f"r_{i}", "slot": i, "time": _t.time(), "finish": "stop",
                          "prompt_tokens": 100, "output_tokens": 10, "duration_s": 1.0}
                         for i in range(8)],
            "totals": {"requests": 10, "prompt": 1000, "written": 100, "since": _t.time() - 100},
            "best": {}, "conversation": {}, "slots": slots, "models": [{"id": "M-odel"}],
        }

    def titles(lines):
        out = set()
        for t in re.findall(r"╭─ (.+?) ─", "\n".join(lines)):
            # the TASKS title carries live counts (16/16, waiting): that is data, not
            # the panel set — normalize it away before comparing
            out.add("TASKS" if t.startswith("TASKS") else t)
        return sorted(out)

    bm.S = bm.Style(False)
    snap_busy = bm.parse_json(mk(16), "http://x")
    snap_idle = bm.parse_json(mk(0), "http://x")
    for h in (26, 30, 36, 44):
        tb = titles(bm.render_lines(snap_busy, 120, height=h))
        ti = titles(bm.render_lines(snap_idle, 120, height=h))
        check(f"same panel set at height {h} (busy vs idle)", tb == ti, f"busy={tb} idle={ti}")


def t_fill_space():
    """Leftover terminal height gets used: a taller terminal grows the frame (session
    averages, engine facts, more idle rows) instead of leaving blank space, and never
    exceeds the terminal."""
    import time as _t
    slots = [{"id": i, "n_ctx": 262144, "is_processing": i < 2,
              "state": "decoding" if i < 2 else "idle",
              "tok_s": 90.0 if i < 2 else None, "generated": 500 if i < 2 else None,
              "max_tokens": 1024 if i < 2 else None, "prompt_tokens": 1200,
              "prefill_done": 1200, "ctx_used": 1200 if i else None} for i in range(16)]
    frame = {
        "engine": {"model": "M-odel", "max_context": 262144, "version": "0.7.2",
                   "quant": "NVFP4", "kv": "nvfp4", "vram_free_mib": 800},
        "live": {"state": "generating", "slots": {"total": 16, "active": 2}, "tok_s": 90.0},
        "hardware": {"gpus": [{"index": 0, "util": 80, "mem_used": 8 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3, "temp": 70}],
                     "cpu": 40.0, "ram_used": 16 * 1024 ** 3, "ram_total": 32 * 1024 ** 3,
                     "disk_read_mb": 20.0},
        "hardware_static": {"gpus": [{"index": 0, "name": "GPU"}], "cpu_name": "C",
                            "cores": 8, "threads": 16},
        "history": {"tok_s": [90.0] * 60, "prefill_tok_s_mean": [], "gpus": [],
                    "slot_tok_s": []},
        "requests": [{"id": f"r_{i}", "slot": i, "time": _t.time(), "finish": "stop",
                      "prompt_tokens": 100, "output_tokens": 10, "duration_s": 1.0}
                     for i in range(3)],
        "totals": {"requests": 10, "prompt": 1000, "written": 100, "reused": 500,
                   "prompt_ms": 300000.0, "decode_ms": 40000.0, "since": _t.time() - 100},
        "best": {}, "conversation": {}, "slots": slots, "models": [{"id": "M-odel"}],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    short = bm.render_lines(snap, 120, height=26)
    tall = bm.render_lines(snap, 120, height=44)
    check("taller terminal gets a taller frame", len(tall) > len(short),
          f"{len(tall)} vs {len(short)}")
    check("filled frame never exceeds the terminal", len(tall) <= 44, str(len(tall)))
    check("short frame trims instead of overflowing", len(short) <= 26, str(len(short)))
    # with 16 slots the base frame already fills 44 rows, so the fill check runs on a
    # 4-slot box: there the leftover height is real and session averages must appear
    snap_small = bm.parse_json(dict(frame, slots=slots[:4]), "http://x")
    filled = bm.render_lines(snap_small, 120, height=44)
    check("fill adds session averages when there is room",
          "avg prompt" in "\n".join(filled),
          "\n".join(filled)[-200:])


def t_header_strip():
    """The header answers the first question a monitor must ask — is this data fresh? —
    with a state chip, a connection chip, and a fixed-field strip that drops fields from
    the end of its priority list on narrow terminals instead of reshuffling."""
    import time as _t
    slots = [{"id": i, "n_ctx": 262144, "is_processing": i < 3,
              "state": "decoding" if i < 3 else "idle",
              "tok_s": 90.0 if i < 3 else None, "generated": 500 if i < 3 else None,
              "max_tokens": 1024 if i < 3 else None, "prompt_tokens": 1200,
              "prefill_done": 1200, "ctx_used": 1200 if i < 3 else None}
             for i in range(16)]
    frame = {
        "engine": {"model": "M-odel", "max_context": 262144, "version": "0.7.2"},
        "live": {"state": "generating", "slots": {"total": 16, "active": 3}, "tok_s": 98.0,
                 "queued": 1, "queue_depth": 0},
        "hardware": {"gpus": [{"index": 0, "util": 88, "mem_used": 6 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3, "temp": 81, "power": 200,
                               "power_limit": 250}],
                     "cpu": 40.0, "ram_used": 16 * 1024 ** 3, "ram_total": 32 * 1024 ** 3,
                     "disk_read_mb": 20.0},
        "hardware_static": {"gpus": [{"index": 0, "name": "GPU"}], "cpu_name": "C",
                            "cores": 8, "threads": 16},
        "history": {"tok_s": [50.0] + [98.0] * 59, "prefill_tok_s_mean": [],
                    "gpus": [{"index": 0, "util": [60.0] * 30 + [88.0] * 30}],
                    "slot_tok_s": []},
        "requests": [], "totals": {"requests": 5, "prompt": 1000, "written": 100,
                                   "since": _t.time() - 9000},
        "best": {}, "conversation": {}, "slots": slots, "models": [{"id": "M-odel"}],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    lines = bm.render_lines(snap, 120, fit=False, conn="live", fresh_s=1.0)
    head, strip = lines[0], lines[1]
    check("head carries the state", "● Generating" in head, head)
    check("connection chip live", "● live" in head, head)
    for frag in ("98.0", "tok/s", "▲", "queue 0/1", "GPU0 88%", "slots 3/16",
                 "VRAM 50%", "lifetime 2.5h"):
        check(f"strip field {frag!r}", frag in strip, strip)
    stale = bm.render_lines(snap, 120, fit=False, conn="live", fresh_s=20.0)
    check("stale data says STALE", "STALE" in stale[0], stale[0])
    narrow = bm.render_lines(snap, 70, fit=False, conn="poll", fresh_s=1.0)
    check("narrow strip drops lifetime first, keeps speed",
          "tok/s" in narrow[1] and "lifetime" not in narrow[1], narrow[1])
    plain = bm.render_lines(snap, 120, fit=False)
    check("no connection chip without connection info",
          "[●" not in plain[0] and "[○" not in plain[0] and "[×" not in plain[0], plain[0])


def t_color_bands():
    """One threshold table for every percentage (Dord's #2): load, temp and power share
    the same language; idle is rest (dim), never 'active green'; done requests recede."""
    check("load bands", (bm._load_color(90), bm._load_color(75), bm._load_color(30),
                         bm._load_color(10), bm._load_color(None))
          == ("bright_red", "yellow", "white", "dim", "bright_black"))
    check("temp bands", (bm._temp_color(95), bm._temp_color(82), bm._temp_color(60),
                         bm._temp_color(None))
          == ("bright_red", "yellow", "white", "bright_black"))
    check("power bands", (bm._power_color(90), bm._power_color(72), bm._power_color(40))
          == ("bright_red", "yellow", "white"))
    check("idle server state is rest, not active", bm.state_color("idle") == "dim")
    check("done requests recede, errors shout",
          bm._REQ_COLORS["done"] == "dim" and bm._REQ_COLORS["error"] == "bright_red")


def t_fixed_columns():
    """The tile grid shares its column starts between the two rows (fixed by width, Dord's
    #3); request numbers are right-aligned so they form columns; a shared path is printed
    once in the table's title."""
    import re
    import time as _t
    frame = {
        "engine": {"model": "M", "max_context": 262144},
        "live": {"state": "generating", "slots": {"total": 1, "active": 1}, "tok_s": 90.0},
        "hardware": {"gpus": [{"index": 0, "util": 88, "mem_used": 6 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3, "temp": 81, "power": 200,
                               "power_limit": 250,
                               "vram_parts": {"experts": 2 * 1024 ** 3, "kv": 3 * 1024 ** 3,
                                              "other": 1 * 1024 ** 3}},
                              {"index": 1, "util": 40, "mem_used": 4 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3, "temp": 60, "power": 100,
                               "power_limit": 250,
                               "vram_parts": {"experts": 1 * 1024 ** 3, "kv": 2 * 1024 ** 3,
                                              "other": 1 * 1024 ** 3}}],
                     "cpu": 40.0, "ram_used": 16 * 1024 ** 3, "ram_total": 32 * 1024 ** 3,
                     "disk_read_mb": 20.0},
        "hardware_static": {"gpus": [{"index": 0, "name": "GPU A", "bus": "0000:01:00.0"},
                                     {"index": 1, "name": "GPU B", "bus": "0000:4a:00.0"}],
                            "cpu_name": "C", "cores": 8, "threads": 16},
        "history": {"tok_s": [], "prefill_tok_s_mean": [], "gpus": [], "slot_tok_s": []},
        "requests": [{"id": "r_1", "slot": 0, "time": _t.time(), "finish": "stop",
                      "prompt_tokens": 228, "output_tokens": 586, "duration_s": 6.0,
                      "path": "/v1/chat/completions"},
                     {"id": "r_2", "slot": 1, "time": _t.time(), "finish": "stop",
                      "prompt_tokens": 3300, "output_tokens": 60, "duration_s": 79.0,
                      "path": "/v1/chat/completions"}],
        "totals": {}, "best": {}, "conversation": {},
        "slots": [{"id": 0, "n_ctx": 262144, "is_processing": True, "state": "decoding",
                   "tok_s": 90.0, "generated": 500, "max_tokens": 1024,
                   "prompt_tokens": 1200, "prefill_done": 1200, "ctx_used": 1200}],
        "models": [{"id": "M"}],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    lines = bm.render_lines(snap, 160, fit=False)
    row1 = next((l for l in lines if "╭─ Speed" in l), "")
    row2 = next((l for l in lines if "╭─ Power" in l), "")
    pairs = (("Speed", "Power"), ("GPU load", "PCIe"), ("VRAM", "CPU"), ("GPU temp", "Disk read"))
    offs = [(row1.find("╭─ " + a), row2.find("╭─ " + b)) for a, b in pairs]
    check("tile columns share their starts", all(x >= 0 and x == y for x, y in offs), str(offs))
    rows = [l for l in lines if re.search(r"\b228\b|\b3,300\b", l)]   # the two rows' PROMPT cells
    check("both request rows present", len(rows) == 2, str(rows))
    if len(rows) == 2:
        e1 = rows[0].rfind("228") + 3
        e2 = rows[1].rfind("3,300") + 5
        check("request numbers right-align (same end column)", e1 == e2, f"{e1} vs {e2}")
    path_lines = [l for l in lines if "/v1/" in l]
    check("shared path printed once, in the header",
          len(path_lines) == 1 and "r_" not in path_lines[0], str(path_lines[:1]))


def t_strip_polarity():
    """Dord's round-1 fixes: trend arrows carry per-field polarity (F1), the tok/s anchor
    never moves between idle and generating (F2), and an empty queue reads 'queue 0' (F3)."""
    base = {
        "engine": {"model": "M", "max_context": 262144},
        "hardware": {"gpus": [{"index": 0, "util": 50, "mem_used": 4 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3}],
                     "cpu": 20.0, "ram_used": 8 * 1024 ** 3, "ram_total": 32 * 1024 ** 3},
        "hardware_static": {"gpus": [{"index": 0, "name": "GPU"}], "cpu_name": "C",
                            "cores": 8, "threads": 16},
        "history": {"tok_s": [], "prefill_tok_s_mean": [], "gpus": [], "slot_tok_s": []},
        "requests": [], "totals": {}, "best": {}, "conversation": {}, "slots": [],
        "models": [],
    }
    busy = dict(base, live={"state": "generating", "slots": {"total": 4, "active": 1},
                            "tok_s": 98.0, "queued": 2, "queue_depth": 0})
    idle = dict(base, live={"state": "idle", "slots": {"total": 4, "active": 0},
                            "tok_s": None, "queued": 0, "queue_depth": 0})
    snap_busy = bm.parse_json(busy, "http://x")
    snap_idle = bm.parse_json(idle, "http://x")
    bm.S = bm.Style(False)
    strip_b = bm.render_lines(snap_busy, 120, fit=False)[1]
    strip_i = bm.render_lines(snap_idle, 120, fit=False)[1]
    check("idle keeps the tok/s anchor in the same column",
          "0.0 tok/s" in strip_i and strip_i.index("tok/s") == strip_b.index("tok/s"),
          f"idle={strip_i!r} busy={strip_b!r}")
    check("empty queue reads 'queue 0'", "queue 0 ·" in strip_i, strip_i)
    check("waiting queue shows the pair", "queue 0/2" in strip_b, strip_b)
    old_g = bm.G
    try:
        bm.G = bm._Glyphs(False)   # ascii glyphs: deterministic comparison
        check("speed trend: up green, down yellow",
              bm._trend_color(False, bm.G.up) == "bright_green"
              and bm._trend_color(False, bm.G.down) == "yellow")
        check("load trend: up yellow (toward red), down dim (recedes)",
              bm._trend_color(True, bm.G.up) == "yellow"
              and bm._trend_color(True, bm.G.down) == "dim")
        check("no arrow, no colour", bm._trend_color(False, "") == ""
              and bm._trend_color(True, "") == "")
    finally:
        bm.G = old_g


def t_engine_models_merge():
    """Round 2 (#4): ENGINE and MODELS are one 'ENGINE · MODELS' panel in both column
    modes — the merge is a fixed rule by width, never by load (busy and idle frames
    show the same panel set)."""
    import re
    import time as _t
    frame = {
        "engine": {"model": "M-odel", "max_context": 262144, "version": "0.7.2",
                   "vram_free_mib": 800, "quant": "NVFP4"},
        "live": {"state": "generating", "slots": {"total": 16, "active": 2}, "tok_s": 90.0},
        "hardware": {"gpus": [{"index": 0, "util": 80, "mem_used": 8 * 1024 ** 3,
                               "mem_total": 12 * 1024 ** 3, "temp": 70}],
                     "cpu": 40.0, "ram_used": 16 * 1024 ** 3, "ram_total": 32 * 1024 ** 3,
                     "disk_read_mb": 20.0},
        "hardware_static": {"gpus": [{"index": 0, "name": "GPU"}], "cpu_name": "C",
                            "cores": 8, "threads": 16},
        "history": {"tok_s": [90.0] * 60, "prefill_tok_s_mean": [], "gpus": [],
                    "slot_tok_s": []},
        "requests": [{"id": "r_1", "slot": 0, "time": _t.time(), "finish": "stop",
                      "prompt_tokens": 100, "output_tokens": 10, "duration_s": 1.0}],
        "totals": {"requests": 10, "prompt": 1000, "written": 100, "since": _t.time() - 100},
        "best": {}, "conversation": {},
        "slots": [{"id": i, "n_ctx": 262144, "is_processing": i < 2,
                   "state": "decoding" if i < 2 else "idle",
                   "tok_s": 90.0 if i < 2 else None, "generated": 500 if i < 2 else None,
                   "max_tokens": 1024 if i < 2 else None, "prompt_tokens": 1200,
                   "prefill_done": 1200, "ctx_used": 1200 if i < 2 else None}
                  for i in range(16)],
        "models": [{"id": "M-odel", "status": "loaded", "n_ctx": 262144}],
    }
    snap = bm.parse_json(frame, "http://x")
    bm.S = bm.Style(False)
    for w, label in ((120, "two-column"), (100, "single-column")):
        # fit=False: the structural check is about the panel set per width mode, not
        # about ladder trims (a short single-column terminal legitimately drops panels)
        titles = set(re.findall(r"╭─ (.+?) ─", "\n".join(
            bm.render_lines(snap, w, fit=False))))
        check(f"{label}: merged ENGINE · MODELS panel present", "ENGINE · MODELS" in titles,
              str(sorted(titles)))
        check(f"{label}: no separate ENGINE / MODELS panels",
              "ENGINE" not in titles and "MODELS" not in titles, str(sorted(titles)))
    # F6: with no models the panel must not promise them — adaptive title
    snap_nom = bm.parse_json(dict(frame, models=[]), "http://x")
    titles = set(re.findall(r"╭─ (.+?) ─", "\n".join(
        bm.render_lines(snap_nom, 120, fit=False))))
    check("no models: title says ENGINE, never promises MODELS",
          "ENGINE" in titles and "ENGINE · MODELS" not in titles, str(sorted(titles)))


for fn in (t_no_key, t_wrong_key, t_correct_key_once, t_model_flag, t_json_mode,
           t_prometheus_flag, t_auto_detect, t_looks_prometheus_units,
           t_watch_live, t_watch_401, t_conn_refused, t_404,
           t_sparse_payload, t_garbage_payload, t_format_units,
           t_state_stream_frames, t_state_stream_auth, t_metrics_no_slot_rows,
           t_tasks_render, t_watch_state_stream, t_watch_stream_fallback,
           t_bounded_memory, t_essentials_render, t_height_fit, t_ascii_glyphs, t_painter,
           t_frame_alignment, t_layout_stability, t_fill_space,
           t_header_strip, t_color_bands, t_fixed_columns, t_strip_polarity,
           t_engine_models_merge):
    safe(fn.__name__, fn)

passed = sum(1 for _, ok, _ in RESULTS if ok)
failed = len(RESULTS) - passed
print(f"\n{passed} passed, {failed} failed, {len(RESULTS)} total", flush=True)

for srv in SERVERS:
    try:
        srv.shutdown()
    except Exception:
        pass

sys.exit(1 if failed else 0)
