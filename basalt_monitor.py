#!/usr/bin/env python3
"""basalt-monitor — a faithful CLI resource monitor for a Basalt inference server.

Basalt (https://github.com/jesdga95/basalt) is a local LLM inference engine. Its
``GET /metrics`` endpoint is the authoritative source of live resource data. This
tool reads that endpoint and renders a resource dashboard in the terminal.

It speaks Basalt's *own* format, which is why it is faithful where a Strata-shaped
monitor is not:

* Basalt returns a rich **JSON** object by default (engine, live, hardware,
  hardware_static, history, requests, totals, best, conversation).
* Basalt returns **Prometheus text** (``basalt_*`` metrics) when the client asks
  (``Accept: text/plain`` or ``?format=prometheus``). This tool auto-detects either.
* Basalt's GPU history is a *nested per-card* structure (``history.gpus[i].util``),
  and its hardware block nests each card under ``hardware.gpus`` — not the flat
  ``gpu_util`` / ``gpu_mem_used`` keys a Strata monitor expects. This tool parses
  Basalt's real shape.
* Basalt serves several requests at once in engine *slots*; the web dashboard's
  Slots tab shows them side by side. This tool's TASKS board does the same: one
  row per slot (decoding, reading its prompt, idle, preempted) plus the waiting
  queue, fed by the pushed state stream ``/api/state/stream`` — the very feed the
  dashboard reads — with ``/metrics`` polling as the fallback.

Standard library only. Runs on any Python 3.8+.

Usage:
    python basalt_monitor.py                       # watch http://127.0.0.1:8080
    python basalt_monitor.py http://host:8080      # a positional URL works too
    python basalt_monitor.py --url http://host:8080 --api-key YOUR_KEY
    python basalt_monitor.py --once                # single snapshot, no loop
    python basalt_monitor.py --json                # machine-readable, one shot
    python basalt_monitor.py --model Qwen4-35B-A3B # pin one model's service (polls)
    python basalt_monitor.py --no-stream           # poll /metrics, skip the state stream
    python basalt_monitor.py --interval 2 --no-color
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque

# ---------------------------------------------------------------------------------------------
# terminal plumbing
# ---------------------------------------------------------------------------------------------

IS_WINDOWS = os.name == "nt"


def _enable_windows_ansi() -> None:
    """Turn on Virtual Terminal processing so ANSI colors work in cmd / PowerShell / Windows Terminal."""
    if not IS_WINDOWS:
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def _stdout_utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:
        pass


def _color_enabled(forced: bool | None) -> bool:
    if forced is not None:
        return forced
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


# ANSI --------------------------------------------------------------------------------------------
_RESET = "\x1b[0m"
_STYLES = {
    "reset": 0, "bold": 1, "dim": 2, "italic": 3, "underline": 4,
    "black": 30, "red": 31, "green": 32, "yellow": 33, "blue": 34,
    "magenta": 35, "cyan": 36, "white": 37,
    "bright_black": 90, "bright_red": 91, "bright_green": 92, "bright_yellow": 93,
    "bright_blue": 94, "bright_magenta": 95, "bright_cyan": 96, "bright_white": 97,
}


class Style:
    """ANSI wrapper that degrades to plain text when color is off."""

    def __init__(self, enabled: bool):
        self.on = enabled

    def __call__(self, text: str, *names: str) -> str:
        if not self.on or not names:
            return text
        codes = ";".join(str(_STYLES[n]) for n in names if n in _STYLES)
        return f"\x1b[{codes}m{text}{_RESET}" if codes else text

    def __getattr__(self, name):
        if name in _STYLES:
            return lambda text: self(text, name)
        raise AttributeError(name)


S = Style(False)  # replaced in main()

_ANSI_RE = None


def _ansi_re():
    global _ANSI_RE
    if _ANSI_RE is None:
        import re
        _ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
    return _ANSI_RE


def vis(s: str) -> int:
    """Visible width of a string (ANSI escape codes do not count)."""
    return len(_ansi_re().sub("", s))


def padr(s: str, width: int) -> str:
    """Left-align *s* to a visible *width*, keeping any color codes intact."""
    pad = width - vis(s)
    return s + (" " * pad if pad > 0 else "")


def padl(s: str, width: int) -> str:
    pad = width - vis(s)
    return (" " * pad if pad > 0 else "") + s


def clip(s: str, width: int) -> str:
    if vis(s) <= width:
        return s
    plain = _ansi_re().sub("", s)
    return plain[: max(0, width - 1)] + G.ell


# ---------------------------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------------------------

_GIB = 1024.0 ** 3
_MIB = 1024.0 ** 2


def fmt_bytes(n) -> str:
    if n is None:
        return G.dash
    try:
        n = float(n)
    except (TypeError, ValueError):
        return G.dash
    if n >= _GIB:
        return f"{n / _GIB:.1f} GiB"
    if n >= _MIB:
        return f"{n / _MIB:.0f} MiB"
    return f"{n:.0f} B"


def gib(n) -> float | None:
    if n is None:
        return None
    try:
        return float(n) / _GIB
    except (TypeError, ValueError):
        return None


def fmt_num(v, nd=1, suffix="") -> str:
    if v is None:
        return G.dash
    try:
        return f"{float(v):.{nd}f}{suffix}"
    except (TypeError, ValueError):
        return G.dash


def fmt_int(v) -> str:
    if v is None:
        return G.dash
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return G.dash


def spark(values, width: int | None = None, lo: float | None = None, hi: float | None = None,
          ramp: str | None = None) -> str:
    """A unicode sparkline over *values*. Normalises by min/max unless lo/hi given.
    `ramp` overrides the default glyph ramp (the ascii mode brings its own)."""
    vals = [v for v in (values or []) if isinstance(v, (int, float))]
    if not vals:
        return ""
    ramp = ramp if ramp is not None else G.spark
    if width is not None:
        vals = vals[-width:]
    vmin = lo if lo is not None else min(vals)
    vmax = hi if hi is not None else max(vals)
    if vmax <= vmin:
        mid = ramp[len(ramp) // 2]
        return mid * len(vals)
    span = vmax - vmin
    out = []
    for v in vals:
        idx = int((v - vmin) / span * (len(ramp) - 1))
        out.append(ramp[max(0, min(len(ramp) - 1, idx))])
    return "".join(out)


def bar(frac, width: int, fill: str | None = None, empty: str | None = None) -> str:
    fill = G.on if fill is None else fill
    empty = G.off if empty is None else empty
    if frac is None:
        return empty * width
    frac = max(0.0, min(1.0, float(frac)))
    filled = int(round(frac * width))
    return fill * filled + empty * (width - filled)


def pct(used, total) -> float | None:
    if not used or not total:
        return None
    try:
        return float(used) / float(total) * 100.0
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def state_color(state: str) -> str:
    # one language for every state on screen: idle is rest (dim), never "active green";
    # only slot-idle stays bright_black (a dead cell, not a resting server)
    return {
        "generating": "bright_green", "reading": "bright_cyan", "idle": "dim",
        "loading": "yellow", "queued": "yellow", "asleep": "bright_black",
        "unloaded": "bright_black", "error": "bright_red", "starting": "yellow",
    }.get((state or "").lower(), "white")


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


# ---------------------------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------------------------

class MonitorError(Exception):
    pass


def _build_url(base: str, model: str | None, prometheus: bool) -> str:
    base = base.rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    url = base + "/metrics"
    qs = []
    if model:
        qs.append("model=" + model)
    if prometheus:
        qs.append("format=prometheus")
    if qs:
        url += "?" + "&".join(qs)
    return url


def fetch(base: str, api_key: str | None, model: str | None, timeout: float,
          prometheus: bool = False) -> tuple[bytes, str]:
    """GET /metrics. Returns (body, content_type). Raises MonitorError on transport/HTTP failure."""
    import urllib.error
    import urllib.request

    url = _build_url(base, model, prometheus)
    req = urllib.request.Request(url, method="GET")
    req.add_header("Accept", "text/plain" if prometheus else "application/json, */*")
    req.add_header("User-Agent", "basalt-monitor/1.0")
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
        req.add_header("x-api-key", api_key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            ctype = (resp.headers.get("Content-Type") or "").lower()
            return body, ctype
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:200]
        except Exception:
            pass
        if e.code == 401:
            raise MonitorError(f"server asked for an API key (401). Pass --api-key or set BASEALT_API_KEY. {detail}")
        if e.code == 404:
            raise MonitorError(f"no /metrics at {url} (404). Wrong --url, or not a Basalt server? {detail}")
        raise MonitorError(f"HTTP {e.code} from {url}. {detail}")
    except urllib.error.URLError as e:
        raise MonitorError(f"cannot reach {url}: {e.reason}")
    except Exception as e:  # noqa: BLE001
        raise MonitorError(f"cannot reach {url}: {e}")


def looks_prometheus(ctype: str, body: bytes) -> bool:
    if "text/plain" in ctype:
        return True
    head = body[:64].lstrip()
    return head.startswith(b"#") or b"basalt_" in body[:4096]


def _stream_url(base: str) -> str:
    base = base.rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    return base + "/api/state/stream"


def sse_frames(base: str, api_key: str | None, timeout: float):
    """Yield the JSON payloads of Basalt's pushed state stream (``/api/state/stream``), the feed the
    web dashboard reads. Each payload is a full metrics frame with the per-slot task rows
    (``include_slots=True``). One connection, nothing kept but the frame in hand.

    Raises MonitorError on connect/HTTP failure, on a read timeout or when the server closes the
    stream; the caller decides whether to reconnect or fall back to polling."""
    import http.client
    import socket
    from urllib.parse import urlsplit

    url = _stream_url(base)
    u = urlsplit(url)
    headers = {"Accept": "text/event-stream", "Cache-Control": "no-cache",
               "User-Agent": "basalt-monitor/1.0", "Accept-Encoding": "identity"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
        headers["x-api-key"] = api_key
    conn = None
    try:
        host = u.hostname
        if not host:
            raise MonitorError(f"cannot parse a host out of {url}")
        if u.scheme == "https":
            import ssl
            conn = http.client.HTTPSConnection(host, u.port, timeout=timeout,
                                              context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, u.port, timeout=timeout)
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        if resp.status == 401:
            raise MonitorError("state stream asked for an API key (401). Pass --api-key or set BASALT_API_KEY.")
        if resp.status != 200:
            detail = ""
            try:
                detail = resp.read(200).decode("utf-8", "replace")
            except Exception:
                pass
            if resp.status == 404:
                raise MonitorError(f"no /api/state/stream at {base} (404). An older Basalt, or not a Basalt server? {detail}")
            raise MonitorError(f"HTTP {resp.status} from the state stream at {base}. {detail}")
        data_lines: list[str] = []
        while True:
            try:
                raw = resp.readline()
            except socket.timeout:
                raise MonitorError("state stream went silent (read timeout)")
            except OSError as e:
                raise MonitorError(f"state stream connection lost: {e}")
            if not raw:
                raise MonitorError("state stream closed by the server")
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line:                                   # blank line: the event ends here
                if data_lines:
                    payload = "\n".join(data_lines)
                    data_lines = []
                    try:
                        yield json.loads(payload)
                    except json.JSONDecodeError:
                        pass
                continue
            if line.startswith(":"):                       # a heartbeat or a comment
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
            # event:/id:/retry: lines carry nothing this monitor needs
    except MonitorError:
        raise
    except Exception as e:  # noqa: BLE001
        raise MonitorError(f"cannot reach the state stream at {url}: {e}")
    finally:
        for closer in (lambda: conn and conn.close(),):
            try:
                closer()
            except Exception:
                pass


# ---------------------------------------------------------------------------------------------
# parsing: JSON  ->  snapshot
# ---------------------------------------------------------------------------------------------

def _gpu_name(static_gpus, index, position):
    if isinstance(static_gpus, list):
        for g in static_gpus:
            if isinstance(g, dict) and g.get("index") == index:
                return g.get("name")
        if 0 <= position < len(static_gpus) and isinstance(static_gpus[position], dict):
            return static_gpus[position].get("name")
    return None


def parse_json(data: dict, base: str) -> dict:
    engine = data.get("engine") if isinstance(data.get("engine"), dict) else {}
    live = data.get("live") if isinstance(data.get("live"), dict) else {}
    hw = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
    static = data.get("hardware_static") if isinstance(data.get("hardware_static"), dict) else {}
    history = data.get("history") if isinstance(data.get("history"), dict) else {}
    totals = data.get("totals") if isinstance(data.get("totals"), dict) else {}
    best = data.get("best") if isinstance(data.get("best"), dict) else {}
    conv = data.get("conversation") if isinstance(data.get("conversation"), dict) else {}

    static_gpus = static.get("gpus") if isinstance(static.get("gpus"), list) else []
    static_bus = {}
    for sg in (static_gpus or []):
        if isinstance(sg, dict) and sg.get("index") is not None:
            static_bus[sg["index"]] = sg.get("bus")

    # ---- GPU cards (Basalt nests each card under hardware.gpus; name and bus live in hardware_static) ----
    gpus = []
    raw_gpus = hw.get("gpus") if isinstance(hw.get("gpus"), list) else []
    for i, g in enumerate(raw_gpus):
        if not isinstance(g, dict):
            continue
        idx = g.get("index", i)
        vp = g.get("vram_parts") if isinstance(g.get("vram_parts"), dict) else {}
        gpus.append({
            "index": idx,
            "name": g.get("name") or _gpu_name(static_gpus, idx, i),
            "bus": g.get("bus") or static_bus.get(idx),
            "util": _num(g.get("util")),
            "mem_used": _num(g.get("mem_used")),
            "mem_total": _num(g.get("mem_total")),
            "temp": _num(g.get("temp")),
            "power": _num(g.get("power")),
            "power_limit": _num(g.get("power_limit")),
            "pcie_gen": _num(g.get("pcie_gen")),
            "pcie_gen_max": _num(g.get("pcie_gen_max")),
            "pcie_width": _num(g.get("pcie_width")),
            "pcie_rx_mb": _num(g.get("pcie_rx_mb")),
            "pcie_tx_mb": _num(g.get("pcie_tx_mb")),
            "sm_clock": _num(g.get("sm_clock")),
            "mem_clock": _num(g.get("mem_clock")),
            "throttle": g.get("throttle") or None,
            "expert_slots": _num(g.get("expert_slots")),
            "h2d_gbps": _num(g.get("h2d_gbps")),
            "vram_parts": {
                "experts": _num(vp.get("experts")),
                "kv": _num(vp.get("kv")),
                "other": _num(vp.get("other")),
            },
        })

    # ---- RAM (Basalt splits used RAM into the engine's expert tier, page cache and other) ----
    rp = hw.get("ram_parts") if isinstance(hw.get("ram_parts"), dict) else {}
    ram = {
        "used": _num(hw.get("ram_used")),
        "total": _num(hw.get("ram_total")),
        "parts": {"experts": _num(rp.get("experts")), "page_cache": _num(rp.get("page_cache")), "other": _num(rp.get("other"))},
    }

    cpu = {"load": _num(hw.get("cpu")), "cores": _num(static.get("cores")),
           "threads": _num(static.get("threads")), "name": static.get("cpu_name") or None}
    # the server samples disk reads only (telemetry SERIES); write stays None and renders as "—"
    disk = {"read_mb": _num(hw.get("disk_read_mb")), "write_mb": _num(hw.get("disk_write_mb"))}

    # ---- history (server keeps ~60s; nested per-card series) ----
    hist_gpus = []
    for hg in (history.get("gpus") if isinstance(history.get("gpus"), list) else []):
        if not isinstance(hg, dict):
            continue
        hist_gpus.append({
            "index": hg.get("index"),
            "util": hg.get("util") if isinstance(hg.get("util"), list) else [],
            "mem_used": hg.get("mem_used") if isinstance(hg.get("mem_used"), list) else [],
            "temp": hg.get("temp") if isinstance(hg.get("temp"), list) else [],
            "power": hg.get("power") if isinstance(hg.get("power"), list) else [],
            "pcie_rx": hg.get("pcie_rx_mb") if isinstance(hg.get("pcie_rx_mb"), list) else [],
        })
    hist = {
        "tok_s": history.get("tok_s") if isinstance(history.get("tok_s"), list) else [],
        "prefill": history.get("prefill_tok_s_mean") if isinstance(history.get("prefill_tok_s_mean"), list) else [],
        "gpus": hist_gpus,
        # the server's own per-slot decode series (one bounded list per slot); kept by reference, not copied
        "slot_tok_s": [s for s in (history.get("slot_tok_s") if isinstance(history.get("slot_tok_s"), list) else [])
                       if isinstance(s, list)],
        "disk": history.get("disk_hist") if isinstance(history.get("disk_hist"), list) else [],
    }

    # ---- engine facts ----
    spill = engine.get("spill")
    spill_experts = spill_bytes = None
    if isinstance(spill, dict):
        spill_experts = _num(spill.get("experts"))
        spill_bytes = _num(spill.get("bytes"))
    elif isinstance(spill, (int, float)):
        spill_experts = float(spill)
    emap = data.get("experts_map") if isinstance(data.get("experts_map"), dict) else {}
    expert_total = _num(engine.get("expert_total"))
    if expert_total is None:
        expert_total = _num(emap.get("total"))
    engine_out = {
        "model": engine.get("model"),
        "max_context": _num(engine.get("max_context")),
        "expert_slots": _num(engine.get("expert_slots")),
        "expert_total": expert_total,
        "spill_experts": spill_experts,
        "spill_bytes": spill_bytes,
        "error": engine.get("error") or None,
        "version": engine.get("version") if isinstance(engine.get("version"), str) else None,
        "quant": engine.get("quant") if isinstance(engine.get("quant"), str) else None,
        "kv": engine.get("kv") if isinstance(engine.get("kv"), str) else None,
        "vram_free_mib": _num(engine.get("vram_free_mib")),
        "commit": engine.get("commit") if isinstance(engine.get("commit"), str) else None,
        "spec": _num(engine.get("spec")),
        "batch_slots": _num(engine.get("batch_slots")),
    }

    slots = live.get("slots") if isinstance(live.get("slots"), dict) else {}
    load = live.get("load") if isinstance(live.get("load"), dict) else None
    live_out = {
        "state": str(live.get("state") or "idle"),
        "queued": _num(live.get("queued")),
        "tok_s": _num(live.get("tok_s")),
        "prefill_tok_s": _num(live.get("prefill_tok_s_mean")),
        "prompt_tokens": _num(live.get("prompt_tokens")),
        "generated": _num(live.get("generated")),
        "elapsed_s": _num(live.get("elapsed_s")),
        "phase": live.get("phase") if isinstance(live.get("phase"), str) else None,
        "load_percent": _num(load.get("percent")) if load else None,
        "slots_total": _num(slots.get("total")),
        "slots_active": _num(slots.get("active")),
        "queue_depth": _num(slots.get("queue_depth")),
    }

    # ---- parallel tasks: the engine's slots. The state stream carries the per-slot rows
    #      (include_slots=True); plain /metrics carries only the stats above and the waiting queue ----
    slot_rows = []
    for s in (data.get("slots") if isinstance(data.get("slots"), list) else []):
        if not isinstance(s, dict):
            continue
        slot_rows.append({
            "id": s.get("id") if isinstance(s.get("id"), int) else None,
            "n_ctx": _num(s.get("n_ctx")),
            "is_processing": bool(s.get("is_processing")),
            "state": str(s.get("state") or "idle"),
            "api": s.get("api") if isinstance(s.get("api"), str) else None,
            "model": s.get("model") if isinstance(s.get("model"), str) else None,
            "tok_s": _num(s.get("tok_s")),
            "generated": _num(s.get("generated")),
            "max_tokens": _num(s.get("max_tokens")),
            "prompt_tokens": _num(s.get("prompt_tokens")),
            "prefill_done": _num(s.get("prefill_done")),
            "reused": _num(s.get("reused")),
            "ttft_s": _num(s.get("ttft_s")),
            "draft_len": _num(s.get("draft_len")),
            "ctx_used": _num(s.get("ctx_used")),
            "drafts_offered": _num(s.get("drafts_offered")),
            "drafts_accepted": _num(s.get("drafts_accepted")),
            "path": s.get("path") if isinstance(s.get("path"), str) else None,
            "started": _num(s.get("started")),
        })
    queue_rows = []
    for q in (live.get("queue") if isinstance(live.get("queue"), list) else []):
        if not isinstance(q, dict):
            continue
        queue_rows.append({
            "api": q.get("api") if isinstance(q.get("api"), str) else None,
            "model": q.get("model") if isinstance(q.get("model"), str) else None,
            "prompt_tokens": _num(q.get("prompt_tokens")),
            "waited_s": _num(q.get("waited_s")),
        })

    # ---- router scope: every configured model, a swap under way, pooled replicas ----
    models = []
    for m in (data.get("models") if isinstance(data.get("models"), list) else []):
        if not isinstance(m, dict) or not m.get("id"):
            continue
        st = m.get("status") if isinstance(m.get("status"), dict) else {}
        models.append({"id": str(m["id"]),
                       "status": st.get("value") if isinstance(st.get("value"), str) else None,
                       "asleep": bool(m.get("asleep")), "n_ctx": _get(m, "meta", "n_ctx")})
    swap = data.get("swap") if isinstance(data.get("swap"), dict) else None
    replicas = [r for r in (data.get("replicas") if isinstance(data.get("replicas"), list) else [])
                if isinstance(r, dict)]

    # ---- recent requests (Basalt lists up to 12, newest first) ----
    requests = []
    for r in (data.get("requests") if isinstance(data.get("requests"), list) else [])[:8]:
        if not isinstance(r, dict):
            continue
        finish = r.get("finish") or r.get("finish_reason")
        if r.get("error"):
            state = "error"
        elif finish in ("cancelled", "error", "abort"):
            state = "stopped"
        elif finish in ("stop", "length", "tool_calls", None):
            state = "done"
        else:
            state = str(finish)
        tok_s = _num(r.get("decode_tok_s"))
        if tok_s is None:
            out, ms = _num(r.get("output_tokens")), _num(r.get("decode_ms"))
            # strata's request_speed rule: one token has no decode span (a probe showed 1,250 tok/s)
            tok_s = round(out / (ms / 1000.0), 1) if out and out >= 2 and ms and ms > 0 else None
        requests.append({
            "time": _num(r.get("time")),
            "id": r.get("id") if isinstance(r.get("id"), str) else None,
            "slot": _num(r.get("slot")),
            "state": state,
            "path": r.get("path"),
            "prompt_tokens": _num(r.get("prompt_tokens")),
            "reused": _num(r.get("reused")),
            "output_tokens": _num(r.get("output_tokens")),
            "tok_s": tok_s,
            "duration_s": _num(r.get("duration_s")),
            "hit_rate": _num(r.get("hit_rate")),
            "ttft_s": _num(r.get("ttft_s")),
            "prompt_ms": _num(r.get("prompt_ms")),
            "drafts_offered": _num(r.get("drafts_offered")),
            "drafts_accepted": _num(r.get("drafts_accepted")),
        })

    totals_out = {
        "requests": _num(totals.get("requests")),
        "prompt_tokens": _num(totals.get("prompt")),
        "gen_tokens": _num(totals.get("written")),
        "reused_tokens": _num(totals.get("reused")),
        "prompt_ms": _num(totals.get("prompt_ms")),
        "decode_ms": _num(totals.get("decode_ms")),
        "since": _num(totals.get("since")),
    }
    best_out = {
        "decode_tok_s": _get(best, "decode", "tok_s"),
        "prefill_tok_s": _get(best, "prefill", "tok_s"),
    }

    return {
        "format": "json", "url": base, "sampled_at": _num(data.get("time")),
        "engine": engine_out, "live": live_out, "gpus": gpus, "ram": ram, "cpu": cpu, "disk": disk,
        "history": hist, "requests": requests, "totals": totals_out, "best": best_out,
        "conversation": conv, "static": {"driver": static.get("driver"), "cuda": static.get("cuda")},
        "slots": slot_rows, "queue": queue_rows, "models": models, "swap": swap, "replicas": replicas,
    }


# ---------------------------------------------------------------------------------------------
# parsing: Prometheus text  ->  snapshot   (history accumulated client-side across polls)
# ---------------------------------------------------------------------------------------------

class PrometheusHistory:
    """Rolling client-side history for Prometheus mode (the server sends only instantaneous gauges)."""

    def __init__(self, maxlen=60):
        self.maxlen = maxlen
        self.tok_s = deque(maxlen=maxlen)
        self.prefill = deque(maxlen=maxlen)
        self.gpus = {}  # index -> {util, mem_used, temp, power, pcie_rx} deques

    def _gpu(self, index):
        if index not in self.gpus:
            self.gpus[index] = {k: deque(maxlen=self.maxlen) for k in ("util", "mem_used", "temp", "power", "pcie_rx")}
        return self.gpus[index]

    def add(self, tok_s, prefill, gpus):
        self.tok_s.append(tok_s)
        self.prefill.append(prefill)
        for g in gpus:
            d = self._gpu(g.get("index", 0))
            d["util"].append(g.get("util"))
            d["mem_used"].append(g.get("mem_used"))
            d["temp"].append(g.get("temp"))
            d["power"].append(g.get("power"))
            d["pcie_rx"].append(g.get("pcie_rx_mb"))

    def snapshot(self):
        return {
            "tok_s": list(self.tok_s), "prefill": list(self.prefill), "slot_tok_s": [],
            "gpus": [{"index": i, **{k: list(v[k]) for k in v}} for i, v in sorted(self.gpus.items())],
        }


def parse_prometheus(text: str, base: str, hist: PrometheusHistory) -> dict:
    """Parse Basalt's basalt_* Prometheus text into the same snapshot shape."""
    # labels per metric family, gathered by (name, labelset)
    values = {}   # name -> list of (labels_dict, value)
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # metric line: name{labels} value [timestamp]
        if "{" in line:
            name, rest = line.split("{", 1)
            labels_blob, _, tail = rest.partition("}")
            labels = {}
            for part in _split_labels(labels_blob):
                if "=" in part:
                    k, v = part.split("=", 1)
                    labels[k.strip()] = v.strip().strip('"')
            value = _prom_value(tail)
        else:
            name, _, tail = line.partition(" ")
            labels = {}
            value = _prom_value(tail)
        if value is None:
            continue
        values.setdefault(name.strip(), []).append((labels, value))

    def one(name, labels_match=None, default=None):
        for labels, v in values.get(name, []):
            if labels_match is None or all(labels.get(k) == val for k, val in labels_match.items()):
                return v
        return default

    def many(name):
        return [(labels, v) for labels, v in values.get(name, [])]

    # model label (first one seen)
    model = None
    for name in ("basalt_decode_tokens_per_second", "basalt_max_context_tokens", "basalt_requests_running"):
        for labels, _ in many(name):
            model = labels.get("model_name")
            break
        if model:
            break

    # GPUs: gather per (gpu index)
    gpu_index = {}
    for labels, v in many("basalt_gpu_memory_used_bytes"):
        gi = labels.get("gpu")
        gpu_index.setdefault(gi, {})["mem_used"] = v
        if labels.get("name"):
            gpu_index[gi]["name"] = labels["name"]
    for labels, v in many("basalt_gpu_memory_total_bytes"):
        gpu_index.setdefault(labels.get("gpu"), {})["mem_total"] = v
    for labels, v in many("basalt_gpu_utilization_ratio"):
        gpu_index.setdefault(labels.get("gpu"), {})["util"] = v * 100.0 if v is not None else None
    for labels, v in many("basalt_gpu_temperature_celsius"):
        gpu_index.setdefault(labels.get("gpu"), {})["temp"] = v
    for labels, v in many("basalt_gpu_power_watts"):
        gpu_index.setdefault(labels.get("gpu"), {})["power"] = v
    for labels, v in many("basalt_gpu_expert_slots"):
        gpu_index.setdefault(labels.get("gpu"), {})["expert_slots"] = v
    # vram parts
    for labels, v in many("basalt_gpu_memory_part_bytes"):
        gi, part = labels.get("gpu"), labels.get("part")
        if part in ("experts", "kv", "other"):
            gpu_index.setdefault(gi, {}).setdefault("vram_parts", {})[part] = v

    gpus = []
    for gi in sorted(gpu_index, key=lambda x: (x is None, str(x))):
        d = gpu_index[gi]
        vp = d.get("vram_parts", {})
        gpus.append({
            "index": int(gi) if (gi or "").isdigit() else gi,
            "name": d.get("name"),
            "util": d.get("util"), "mem_used": d.get("mem_used"), "mem_total": d.get("mem_total"),
            "temp": d.get("temp"), "power": d.get("power"), "power_limit": None,
            "pcie_gen": None, "pcie_gen_max": None, "pcie_width": None, "pcie_rx_mb": None, "pcie_tx_mb": None,
            "sm_clock": None, "mem_clock": None, "throttle": None,
            "expert_slots": d.get("expert_slots"), "h2d_gbps": None,
            "vram_parts": {"experts": vp.get("experts"), "kv": vp.get("kv"), "other": vp.get("other")},
        })

    # RAM
    ram_used = one("basalt_ram_used_bytes")
    ram_total = one("basalt_ram_total_bytes")
    rp = {}
    for labels, v in many("basalt_ram_part_bytes"):
        if labels.get("part") in ("experts", "page_cache", "other"):
            rp[labels["part"]] = v
    ram = {"used": ram_used, "total": ram_total,
           "parts": {"experts": rp.get("experts"), "page_cache": rp.get("page_cache"), "other": rp.get("other")}}

    # requests / throughput / context
    running = one("basalt_requests_running", default=0)
    waiting = one("basalt_requests_waiting", default=0)
    tok_s = one("basalt_decode_tokens_per_second")
    prefill = one("basalt_prefill_tokens_per_second")
    max_ctx = one("basalt_max_context_tokens")

    # model state: the state whose gauge is 1
    state = "idle"
    for labels, v in many("basalt_model_state"):
        if v and v >= 1:
            state = labels.get("state", "idle")
            break

    # experts / spill
    expert_total = one("basalt_experts")
    spill_experts = one("basalt_experts_spilled")
    spill_bytes = one("basalt_experts_spilled_bytes")
    expert_slots = None
    if gpus:
        expert_slots = sum(g.get("expert_slots") or 0 for g in gpus) or None

    # totals (counters)
    totals_out = {
        "requests": None,
        "prompt_tokens": one("basalt_prompt_tokens_total"),
        "gen_tokens": one("basalt_generation_tokens_total"),
        "reused_tokens": one("basalt_prefix_cache_hit_tokens_total"),
        "prompt_ms": (one("basalt_prompt_seconds_total") or 0) * 1000.0 if one("basalt_prompt_seconds_total") is not None else None,
        "decode_ms": (one("basalt_decode_seconds_total") or 0) * 1000.0 if one("basalt_decode_seconds_total") is not None else None,
    }

    # feed client-side history
    hist.add(tok_s, prefill, [{"index": g.get("index"), "util": g.get("util"), "mem_used": g.get("mem_used"),
                               "temp": g.get("temp"), "power": g.get("power"), "pcie_rx_mb": None} for g in gpus])

    return {
        "format": "prometheus", "url": base, "sampled_at": time.time(),
        "engine": {"model": model, "max_context": max_ctx, "expert_slots": expert_slots, "expert_total": expert_total,
                   "spill_experts": spill_experts, "spill_bytes": spill_bytes, "error": None},
        "live": {"state": state, "queued": waiting, "tok_s": tok_s, "prefill_tok_s": prefill,
                 "prompt_tokens": None, "generated": None, "elapsed_s": None, "phase": None,
                 "load_percent": None,
                 "slots_total": None, "slots_active": running, "queue_depth": waiting},
        "gpus": gpus, "ram": ram, "cpu": {"load": None, "cores": None, "threads": None, "name": None},
        "disk": {"read_mb": None}, "history": hist.snapshot(), "requests": [],
        "totals": totals_out, "best": {"decode_tok_s": None, "prefill_tok_s": None},
        "conversation": {}, "static": {"driver": None, "cuda": None},
        # the Prometheus format carries no per-slot rows, no queue detail and no model list
        "slots": [], "queue": [], "models": [], "swap": None, "replicas": [],
    }


def _split_labels(blob: str):
    out, cur, in_q = [], "", False
    for ch in blob:
        if ch == '"':
            in_q = not in_q
            cur += ch
        elif ch == "," and not in_q:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return out


def _prom_value(tail: str):
    tail = tail.strip().split()[0] if tail.strip() else ""
    try:
        return float(tail)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------
# rendering: strata-style bordered panels, fitted to the terminal, redrawn without flicker
#
# The template follows the strata monitor: a header panel (name / state / connection), two
# stacks of titled panels (SERVING, PERFORMANCE, BATCHING on the left; HARDWARE, RESOURCES,
# TASKS on the right), a full-width RECENT REQUESTS table and a footer line. Width and height
# are budgets: every section trims itself ("+N more") instead of overflowing. A frame taller
# than the screen scrolls on every redraw, and that scrolling is the flicker — so watch
# mode fits each frame to the terminal and paints it with a single write.
# ---------------------------------------------------------------------------------------------

class _Glyphs:
    """Box/meter glyphs, with an ASCII fallback for consoles that cannot show Unicode."""

    def __init__(self, ascii_mode: bool = False):
        if ascii_mode:
            self.tl = self.tr = self.bl = self.br = "+"
            self.h, self.v = "-", "|"
            self.on, self.off = "#", "."
            self.spark = ".:-=+*#@"
            self.chip, self.live, self.poll, self.offl = ">>", "*", "o", "x"
            self.up, self.down = "^", "v"
            # the ascii look is pure ascii: a stdout that cannot encode U+00B7 / U+2014 / U+00B0
            # (cp852, cp874, cp932, ascii) must not raise — every separator and unit goes through G
            self.dot, self.sep = "-", " - "
            self.deg = "C"
            self.ell, self.arrow = ".", "->"
            self.dash = "-"
        else:
            self.tl, self.tr, self.bl, self.br = "╭", "╮", "╰", "╯"
            self.h, self.v = "─", "│"
            self.on, self.off = "█", "░"
            self.spark = "▁▂▃▄▅▆▇█"
            self.chip, self.live, self.poll, self.offl = "▣", "●", "○", "×"
            self.up, self.down = "▲", "▼"
            self.dot, self.sep = "·", " · "
            self.deg = "°C"
            self.ell, self.arrow = "…", "→"
            self.dash = "—"


G = _Glyphs()   # replaced in main() when --ascii / MONITOR_GLYPHS=ascii is asked for

_SLOT_COLORS = {"decoding": "bright_green", "prefill": "bright_cyan",
                "idle": "bright_black", "preempted": "yellow"}


def _lbl(text: str) -> str:
    """A dim 8-column field label, so values line up inside a panel."""
    return S(padr(text, 8), "dim")


def _fmt_k(n) -> str:
    """A compact token count: 942, 3.2k, 1.4M."""
    if n is None:
        return G.dash
    try:
        n = float(n)
    except (TypeError, ValueError):
        return G.dash
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return f"{n:.0f}"


def _fmt_dur(secs) -> str:
    """Compact elapsed time: 45s · 2m05s · 3.2h · 8.9d."""
    if secs is None:
        return G.dash
    try:
        secs = float(secs)
    except (TypeError, ValueError):
        return G.dash
    secs = max(0.0, secs)
    if secs < 60:
        return f"{secs:.0f}s"
    if secs < 3600:
        return f"{int(secs // 60)}m{int(secs % 60):02d}s"
    if secs < 86400:
        return f"{secs / 3600:.1f}h"
    return f"{secs / 86400:.1f}d"


def _load_color(v) -> str:
    """One threshold table for every percentage on screen (Dord's #2): above 85 is
    critical, 70-85 is attention, quiet values recede, the middle stays white."""
    if v is None:
        return "bright_black"
    if v > 85:
        return "bright_red"
    if v >= 70:
        return "yellow"
    if v < 25:
        return "dim"
    return "white"


def _temp_color(v) -> str:
    # F4: the temperature bands (>=80 / >90 °C) are deliberately different from the load
    # bands (>=70 / >85 %): different physical scales, same language (white -> yellow ->
    # bright_red). Do not "fix" one to match the other.
    if v is None:
        return "bright_black"
    return "bright_red" if v > 90 else "yellow" if v >= 80 else "white"


def _power_color(frac) -> str:
    if frac is None:
        return "bright_black"
    return "bright_red" if frac > 85 else "yellow" if frac >= 70 else "white"


_REQ_COLORS = {"done": "dim", "error": "bright_red", "stopped": "yellow",
               "running": "bright_green", "generating": "bright_green", "reading": "bright_cyan",
               "queued": "yellow", "waiting": "yellow", "preempted": "yellow"}


def _panel(title: str, lines: list, width: int, accent: str = "bright_green") -> list:
    """A strata-style bordered box: rounded corners, the title in the top border, dim frame.
    Every line (top border, body, bottom border) is exactly `width` cells wide, or the
    corners zig-zag against the body and the grid looks crooked."""
    if not lines:
        return []
    inner = max(8, width - 4)
    label = f" {title} " if title else ""
    fill = max(0, width - 3 - vis(label))
    out = [S(G.tl + G.h, "dim") + S(label, "bold", accent) + S(G.h * fill + G.tr, "dim")]
    for ln in lines:
        out.append(S(G.v, "dim") + " " + padr(clip(ln, inner), inner) + " " + S(G.v, "dim"))
    out.append(S(G.bl + G.h * (width - 2) + G.br, "dim"))
    return out


def _join_columns(left: list, right: list, lw: int, rw: int) -> list:
    """Two panel stacks side by side (strata's 3:4 grid); the shorter pads with blanks."""
    h = max(len(left), len(right))
    left = left + [""] * (h - len(left))
    right = right + [""] * (h - len(right))
    return [padr(l, lw) + " " + padr(r, rw) for l, r in zip(left, right)]


def _trend(vals) -> str:
    """▲/▼ when the value moved ±8% across the history window (the server sends ~60
    samples ≈ 60s, so this is the trend Dord's #1 asks for)."""
    v = [x for x in (vals or []) if isinstance(x, (int, float)) and not isinstance(x, bool)]
    if len(v) < 10 or not v[0]:
        return ""
    r = v[-1] / v[0]
    return G.up if r >= 1.08 else G.down if r <= 0.92 else ""


def _trend_color(load: bool, tr: str) -> str:
    """Arrow colour with per-field polarity (Dord F1): for throughput a rise is good
    (bright_green) and a drop asks attention (yellow); for load the language is the one
    _load_color already uses — a rise heads toward the red bands (yellow), a drop
    recedes (dim). Same glyph, same direction, honest valence per field."""
    if not tr:
        return ""
    if load:
        return "yellow" if tr == G.up else "dim"
    return "bright_green" if tr == G.up else "yellow"


def _strip_line(snap: dict, width: int) -> str:
    """The header's fixed-field strip: the numbers that matter now, in one deterministic
    order. Narrow terminals drop fields from the end of the priority list (lifetime
    first, speed last) — the order never reshuffles, so the eye learns where to look."""
    live = snap.get("live") or {}
    hist = snap.get("history") or {}
    totals = snap.get("totals") or {}
    gpus = snap.get("gpus") or []
    hist_g = {h.get("index"): h for h in (hist.get("gpus") or [])}
    fields = []
    tok = live.get("tok_s")
    tr = _trend(hist.get("tok_s"))
    if tok is None:
        # F2: the field never disappears — the strip's left anchor stays put between
        # idle and generating, and 0.0 in dim is honest (nothing is being generated)
        fields.append(S(f"{0.0:6.1f}", "dim") + S(" tok/s", "dim"))
    else:
        fields.append(S(f"{tok:6.1f}", "bold", "bright_green") + S(" tok/s", "dim")
                     + (S(" " + tr, _trend_color(False, tr)) if tr else ""))
    # F3: 'queue 0' when nothing waits (fewer digits for the eye), the pair when it does
    qd_i, queued_i = int(live.get("queue_depth") or 0), int(live.get("queued") or 0)
    fields.append(S("queue ", "dim")
                 + (str(qd_i) if qd_i == queued_i == 0 else f"{qd_i}/{queued_i}"))
    hot = max((g for g in gpus if g.get("util") is not None),
              key=lambda g: g["util"], default=None)
    if hot is not None:
        tr = _trend((hist_g.get(hot.get("index")) or {}).get("util"))
        fields.append(S(f"GPU{hot.get('index')} ", "dim") + S(f"{hot['util']:.0f}%", _load_color(hot["util"]))
                     + (S(" " + tr, _trend_color(True, tr)) if tr else ""))
    a, t = live.get("slots_active"), live.get("slots_total")
    if t:
        fields.append(S("slots ", "dim") + f"{int(a or 0)}/{int(t)}")
    vrs = [pct(g.get("mem_used"), g.get("mem_total")) for g in gpus]
    vrs = [v for v in vrs if v is not None]
    if vrs:
        vf = max(vrs)
        fields.append(S("VRAM ", "dim")
                     + S(f"{vf:.0f}%", "bright_blue" if vf < 70 else _load_color(vf)))
    since = totals.get("since")
    if since:
        fields.append(S("lifetime ", "dim") + _fmt_dur(time.time() - since))
    inner = max(20, width - 4)
    while len(fields) > 1 and sum(vis(f) for f in fields) + 3 * (len(fields) - 1) > inner:
        fields.pop()
    return G.sep.join(fields)


# ---- the strata overview top ------------------------------------------------------------------
# The layout follows the strata monitor's Overview (research/strata/terminal/strata_cli/overview.py):
# a head row (identity, address, model + context on the left; the state's phase text with its
# percent and the freshness marker on the right), the fixed-field strip, a rule, a "Model state"
# row with its progress bar, two rows of tiles with sparklines and, on two or more cards, the
# Cards strip. Basalt feeds every number; where strata's server keeps flat series (gpu_util,
# disk_read_mb in history) basalt keeps them per card (history.gpus[i]) or beside the reading
# (hardware.disk_hist), so the tiles read basalt's real shape — never a made-up zero.

STRATA_STATES = ("Idle", "Reading", "Generating", "Queued", "Error")
_PHASE_TEXT = {"Idle": "Waiting for a request", "Reading": "Reading prompt",
               "Generating": "Generating a reply", "Queued": "Requests are queued",
               "Error": "Model unavailable"}
_STATE_COLORS = {"Idle": "dim", "Reading": "bright_cyan", "Generating": "bright_green",
                 "Queued": "yellow", "Error": "bright_red", "Loading": "yellow"}


def _short_gpu(name) -> str:
    """The card's name without the maker prefixes that eat a tile's width (strata's render.short_gpu)."""
    if not name:
        return "graphics card"
    name = str(name)
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD ", "Intel(R) ", "Intel "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _fmt(v, digits=0, unit="") -> str:
    """strata's fmt(): thousands-separated digits, the dash when the server reported none."""
    if v is None:
        return G.dash
    try:
        return f"{float(v):,.{digits}f}{unit}"
    except (TypeError, ValueError):
        return G.dash


def _tokens(v) -> str:
    if v is None:
        return G.dash
    try:
        return f"{float(v):,.0f}"
    except (TypeError, ValueError):
        return G.dash


def _knum(v) -> str:
    """strata's k(): 524288 -> '512K', 942 -> '942'."""
    if v is None:
        return G.dash
    try:
        v = float(v)
    except (TypeError, ValueError):
        return G.dash
    return f"{v / 1024:.0f}K" if v >= 1024 else f"{v:.0f}"


def _sum_series(*series_list) -> list:
    """The element-wise sum of per-card series — a real total, not card 0's; a sample missing
    everywhere stays None (strata flattens its multi-card VRAM history because its server keeps
    one; basalt's history is per card, so the sum is honest)."""
    if not series_list:
        return []
    n = max(len(s) for s in series_list)
    out = []
    for i in range(n):
        vals = [s[i] for s in series_list
                if i < len(s) and isinstance(s[i], (int, float)) and not isinstance(s[i], bool)]
        out.append(sum(vals) if vals else None)
    return out


def _state_word(snap: dict):
    """strata's build() state rule over basalt's raw state. Basalt's loading is shown honestly as
    its own word (the head says 'Loading the model' with its percent); asleep/unloaded fold into
    Idle like strata folds everything else it does not draw. Returns (state_word, state_raw)."""
    live = snap.get("live") or {}
    engine = snap.get("engine") or {}
    state_raw = str(live.get("state") or "idle").lower()
    queued = _num(live.get("queued")) or 0
    if engine.get("error") or state_raw == "error":
        return "Error", state_raw
    if state_raw == "loading":
        return "Loading", state_raw
    if state_raw == "reading":
        return "Reading", state_raw
    if state_raw == "generating":
        return "Generating", state_raw
    if queued > 0 and state_raw not in ("reading", "generating"):
        return "Queued", state_raw
    return "Idle", state_raw


def _progress(snap: dict):
    """(done, total) for the state bar. strata reads live.prompt_read/prompt_total (reading) and
    live.generated/max_tokens (generating); basalt's live carries prompt_tokens/generated and its
    slot rows carry prefill_done/prompt_tokens/max_tokens, so the figures come from the first busy
    slot of the right phase — the pair stays a pair. Loading bars its own percent; idle is the
    hollow track (strata's photo: the server at rest)."""
    live = snap.get("live") or {}
    state_raw = str(live.get("state") or "idle").lower()
    if state_raw == "loading":
        lp = live.get("load_percent")
        return (lp / 100.0, None) if lp is not None else (None, None)
    rows = snap.get("slots") or []
    busy = [r for r in rows if r.get("is_processing")]
    if state_raw == "reading":
        for r in busy:
            if r.get("state") == "prefill":
                return r.get("prefill_done"), r.get("prompt_tokens")
        return None, None
    if state_raw == "generating":
        for r in busy:
            if r.get("state") == "decoding" and r.get("max_tokens"):
                return r.get("generated"), r.get("max_tokens")
        return live.get("generated"), None     # a plain /metrics poll carries no slot rows: no total
    return None, None


def _context_used(snap: dict):
    """strata's rule: while a request runs, its prompt + generated tokens; else the last request's
    prompt + output; None when the server reported neither. The context fill bar reads this."""
    live = snap.get("live") or {}
    engine = snap.get("engine") or {}
    state_word, _ = _state_word(snap)
    reqs = snap.get("requests") or []
    if state_word in ("Reading", "Generating"):
        pt, gen = live.get("prompt_tokens"), live.get("generated")
        if pt is not None and gen is not None:
            return pt + gen, engine.get("max_context")
    if reqs:
        last = reqs[0]
        pt, out = last.get("prompt_tokens"), last.get("output_tokens")
        if pt is not None and out is not None:
            return pt + out, engine.get("max_context")
    return None, engine.get("max_context")


def _speed(snap: dict):
    """(speed, note) exactly as strata's build(): the live rate while generating, the prefill mean
    while reading, else the run's average from the server's totals — not the last request alone (a
    single request is noisy) unless there are no totals yet."""
    live = snap.get("live") or {}
    totals = snap.get("totals") or {}
    state_raw = str(live.get("state") or "idle").lower()
    reqs = snap.get("requests") or []
    if state_raw == "generating" and live.get("tok_s") is not None:
        return live["tok_s"], "now"
    if state_raw == "reading" and live.get("prefill_tok_s") is not None:
        return live["prefill_tok_s"], "reading the prompt"
    out, ms = totals.get("gen_tokens"), totals.get("decode_ms")
    try:
        if out and out >= 2 and ms and ms > 0:
            return round(float(out) / (float(ms) / 1000.0), 1), "average of the run"
    except (TypeError, ValueError):
        pass
    last = reqs[0] if reqs else None
    return (last.get("tok_s") if last else None), "last request"


def _tile(title: str, big: str, sub, series: list, width: int, accent: str = "bright_green",
          big_col: str = "white", spark_on: bool = True,
          lo: float | None = None, hi: float | None = None) -> list:
    """One tile (strata's _tile): a dim-bordered box, the title in the top border, then the big
    value, its note and a sparkline. The sparkline is right-aligned (the newest sample sits at the
    tile's right edge, strata's way). A sub given as a tuple carries the long and short wordings;
    the longest that fits wins and a cut word is never shown (strata 0217 item 11). Five lines,
    always: the box height never jumps with the data."""
    inner = max(4, width - 4)
    if isinstance(sub, (list, tuple)):
        sub = next((s for s in sub if vis(s) <= inner), sub[-1])
    big = clip(str(big or ""), inner)
    sub = clip(str(sub or ""), inner)
    label = f" {title} "
    top = S(G.tl + G.h, "dim") + S(label, "dim") + S(G.h * max(0, width - 3 - vis(label)) + G.tr, "dim")
    bot = S(G.bl + G.h * (width - 2) + G.br, "dim")
    sp_line = " " * inner
    if spark_on and series:
        s = spark(series, inner, lo=lo, hi=hi, ramp=G.spark)
        if s:
            sp_line = S(" " * max(0, inner - vis(s)) + s, accent)
    body = [S(padr(big, inner), "bold", big_col),
            S(padr(sub, inner), "dim") if sub else " " * inner,
            sp_line]
    out = [top]
    for ln in body:
        out.append(S(G.v, "dim") + " " + padr(clip(ln, inner), inner) + " " + S(G.v, "dim"))
    out.append(bot)
    return out


def _tiles_grid(snap: dict, width: int, cfg: dict) -> list:
    """The two tile rows (strata's Overview): Speed, GPU load, VRAM, GPU temp / Power, PCIe, CPU,
    Disk read. Four tiles per row from 78 columns, two below (a tile needs ~18 cells; the words
    that do not fit give way, never cut mid-word). On two or more cards strata's aggregation: the
    busiest card's load, all cards' VRAM and power summed, the hottest card's temperature, the
    slowest link (lane rate x width, every field from that one card; a card with no reading never
    wins) and the Cards strip below names each card. The CPU tile keeps an honest blank sparkline:
    basalt's sampler records no cpu series."""
    per_row = 4 if width >= 78 else 2
    tile_w = max(18, (width - (per_row - 1)) // per_row)
    spark_on = bool(cfg.get("tile_spark", True))
    engine = snap.get("engine") or {}
    hist = snap.get("history") or {}
    cpu = snap.get("cpu") or {}
    disk = snap.get("disk") or {}
    gpus = snap.get("gpus") or []
    multi = len(gpus) >= 2
    hist_by = {h.get("index"): h for h in (hist.get("gpus") or [])}

    def hser(g, key):
        return (hist_by.get(g.get("index")) or {}).get(key) or []

    # ---- aggregate the cards (strata's build() rules)
    if not gpus:
        util = temp = power = plim = used = total = None
        gen = gen_max = width_ = rx = None
        name = None
        util_hist = temp_hist = vram_hist = power_hist = pcie_hist = []
        ncards = 0
    elif multi:
        ncards = len(gpus)
        with_u = [g for g in gpus if g.get("util") is not None]
        busy = max(with_u, key=lambda g: g["util"], default=None)
        util = busy["util"] if busy else None
        util_hist = hser(busy, "util") if busy else []
        us = [g.get("mem_used") for g in gpus if g.get("mem_used") is not None]
        ts = [g.get("mem_total") for g in gpus if g.get("mem_total") is not None]
        used, total = (sum(us) if us else None), (sum(ts) if ts else None)
        vram_hist = _sum_series(*[hser(g, "mem_used") for g in gpus])
        with_t = [g for g in gpus if g.get("temp") is not None]
        hot = max(with_t, key=lambda g: g["temp"], default=None)
        temp = hot["temp"] if hot else None
        temp_hist = hser(hot, "temp") if hot else []
        ps = [g.get("power") for g in gpus if g.get("power") is not None]
        pl = [g.get("power_limit") for g in gpus if g.get("power_limit") is not None]
        power, plim = (sum(ps) if ps else None), (sum(pl) if pl else None)
        power_hist = _sum_series(*[hser(g, "power") for g in gpus])
        rated = [g for g in gpus if g.get("pcie_gen") is not None or g.get("pcie_width") is not None]
        slow = min(rated, key=lambda g: (g.get("pcie_gen") or 0) * (g.get("pcie_width") or 0),
                   default=None)
        if slow:
            gen, gen_max = slow.get("pcie_gen"), slow.get("pcie_gen_max")
            width_, rx = slow.get("pcie_width"), slow.get("pcie_rx_mb")
            pcie_hist = hser(slow, "pcie_rx")
        else:
            gen = gen_max = width_ = rx = None
            pcie_hist = []
        name = None
    else:
        g0 = gpus[0]
        ncards = 1
        util, temp, power, plim = g0.get("util"), g0.get("temp"), g0.get("power"), g0.get("power_limit")
        used, total = g0.get("mem_used"), g0.get("mem_total")
        gen, gen_max = g0.get("pcie_gen"), g0.get("pcie_gen_max")
        width_, rx = g0.get("pcie_width"), g0.get("pcie_rx_mb")
        name = g0.get("name")
        util_hist, temp_hist = hser(g0, "util"), hser(g0, "temp")
        vram_hist, power_hist = hser(g0, "mem_used"), hser(g0, "power")
        pcie_hist = hser(g0, "pcie_rx")

    # ---- the eight tiles
    speed, note = _speed(snap)
    spd_hist = hist.get("tok_s") or []
    ug, tg = gib(used), gib(total)
    vf = pct(used, total)
    es = engine.get("expert_slots")
    specs = [
        ("Speed", (f"{_fmt(speed, 1)} tok/s" if speed is not None else f"{G.dash} tok/s"),
         note, spd_hist, "bright_green", "bright_green" if speed is not None else "dim", None, None),
        ("GPU load", _fmt(util) + " %",
         "no GPU readings" if ncards == 0 else
         ((f"busiest of {ncards} cards", "busiest card") if multi else _short_gpu(name)),
         util_hist, "bright_green", _load_color(util) if util is not None else "dim", 0, 100),
        ("VRAM", (f"{_fmt(ug, 1)} / {_fmt(tg, 0)} GB" if used is not None and total else
                  f"{G.dash} / {G.dash} GB"),
         (f"all {ncards} cards" if multi else
          ((f"{int(es):,} experts cached", f"{int(es):,} experts") if es is not None else "graphics memory")),
         vram_hist, "bright_green",
         ("bright_red" if (vf or 0) > 85 else "yellow" if (vf or 0) >= 70 else "bright_blue")
         if vf is not None else "dim", 0, total),
        ("GPU temp", _fmt(temp) + " " + G.deg, "hottest card" if multi else "",
         temp_hist, "yellow", _temp_color(temp) if temp is not None else "dim", 20, 100),
        ("Power", _fmt(power) + " W",
         ((f"{ncards} cards {G.dot} limit {_fmt(plim)} W", f"{ncards} cards")
          if multi and plim is not None else
          (f"of {_fmt(plim)} W limit" if plim is not None else "")),
         power_hist, "bright_green",
         _power_color((power / plim * 100.0) if power is not None and plim else None)
         if power is not None else "dim", 0, None),
        ("PCIe", (f"Gen{int(gen)}" + (f" x{int(width_)}" if width_ else "")) if gen is not None else "PCIe",
         (f"idle, max Gen{int(gen_max)}" if gen is not None and gen_max is not None and gen < gen_max else
          (f"slowest of {ncards} cards", "slowest card") if multi else
          (f"to GPU {_fmt(rx)} MB/s" if rx is not None else f"to GPU {G.dash}")),
         pcie_hist, "bright_green", "white", 0, None),
        ("CPU", _fmt(cpu.get("load")) + " %",
         ((f"{int(cpu['cores'])} cores {G.dot} {int(cpu['threads'])} threads",
           f"{int(cpu['cores'])} cores", f"{int(cpu['threads'])} threads")
          if cpu.get("cores") or cpu.get("threads") else ""),
         [], "bright_green", _load_color(cpu.get("load")) if cpu.get("load") is not None else "dim", 0, 100),
        ("Disk read", _fmt(disk.get("read_mb"), 1) + " MB/s",
         (f"write {_fmt(disk.get('write_mb'), 1)} MB/s" if disk.get("write_mb") is not None
          else f"write {G.dash}"),
         hist.get("disk") or [], "bright_green", "white", 0, None),
    ]
    tiles = [_tile(t, big, sub, series, tile_w, accent, col, spark_on, lo, hi)
             for t, big, sub, series, accent, col, lo, hi in specs]
    rows = []
    for i in range(0, len(tiles), per_row):
        chunk = tiles[i:i + per_row]
        for r in range(5):
            rows.append(padr(" ".join(t[r] for t in chunk), width))
    return rows


def _cards_strip(snap: dict, width: int) -> list:
    """strata's Cards strip (two or more cards only): one line per card — a small load bar, load %,
    memory, temperature, power and that card's own PCIe link — and a '+N more cards' count beyond
    four. The tiles above say it for the whole computer; the strip says it per card. A window of
    fewer rows (the ladder) drops the strip; each card's figures are still one call away in --json."""
    gpus = [g for g in (snap.get("gpus") or []) if isinstance(g, dict)][:8]
    if len(gpus) < 2:
        return []
    lines = [padr(S("Cards", "bold", "bright_green"), width)]
    shown = gpus[:4]
    names = [_short_gpu(g.get("name")) for g in shown]
    # the pad grows with the longest name (up to 28): a card named 'RTX PRO 6000
    # Blackwell' must not come out truncated when the line has room; clip() takes
    # care of the terminals that do not
    pad = min(28, max(vis(n) for n in names))
    rows = []
    for g, name in zip(shown, names):
        util = g.get("util")
        head = (f"GPU {g.get('index') if g.get('index') is not None else '?'}  "
                + clip(name, pad).ljust(pad) + "  "
                + S(bar((util / 100.0) if util is not None else None, 10), "bright_green") + "  ")
        ug, tg = gib(g.get("mem_used")), gib(g.get("mem_total"))
        mem = f"{_fmt(ug, 1)} / {_fmt(tg, 0)} GB" if ug is not None and tg is not None else G.dash
        temp = _fmt(g.get("temp")) + " " + G.deg
        tail = f"  {str(_fmt(util)):>3} %   {mem:<14}  {temp:>6}   {str(_fmt(g.get('power'))):>4} W"
        gen, wd = g.get("pcie_gen"), g.get("pcie_width")
        link = (f"Gen{int(gen)} x{int(wd)}" if gen is not None and wd is not None else
                f"Gen{int(gen)}" if gen is not None else "")
        rows.append((head, tail, link))
    col = max((vis(l) for _, _, l in rows), default=0)
    for head, tail, link in rows:
        line = head + tail + (("  " + padl(link, col)) if col and link else "")
        lines.append(padr(clip(line, width), width))
    if len(gpus) > 4:
        lines.append(padr(S(f"+ {len(gpus) - 4} more cards", "bright_black"), width))
    return lines


def _head_line(snap: dict, width: int, fresh_s: float | None = None,
               conn: str | None = None) -> str:
    """strata's head row: identity, address, model + context on the left; the state's phase text
    with its percent and the freshness marker on the right. The S2 rule: when room runs out the
    model name gives way first (the context size stays), then the address — the state and its
    marker are the part nobody may lose. The marker is Dord's #6: the connection chip and the
    clock (STALE past 15s — the clock stays even when the rest of the marker drops). Basalt's own
    phase (thinking/answering) rides along when it says something the state does not."""
    state_word, state_raw = _state_word(snap)
    live = snap.get("live") or {}
    engine = snap.get("engine") or {}
    col = _STATE_COLORS.get(state_word, "white")
    dim_col = "dim" if state_word == "Idle" else col
    done, total = _progress(snap)
    pctv = None
    if state_word == "Loading" and live.get("load_percent") is not None:
        pctv = live["load_percent"]
    elif done is not None and total:
        pctv = 100.0 * done / total
    ptext = "Loading the model" if state_word == "Loading" else _PHASE_TEXT[state_word]
    phase = live.get("phase")
    extra = f" {G.dot} {phase}" if phase and phase not in ("decode", "prefill", "prompt", state_raw) else ""

    def mk(short, show_pct, show_extra, show_clock):
        s = S(f"{G.live} {state_word if short else ptext}", dim_col)
        if show_pct and pctv is not None and state_word in ("Reading", "Generating", "Loading"):
            s += S(f" {G.dot} {pctv:.0f}%", dim_col)
        if show_extra and extra:
            s += S(extra, "dim")
        if conn:
            dot, ccol = {"live": (G.live, "bright_green"), "poll": (G.poll, "yellow"),
                         "offline": (G.offl, "bright_red")}.get(conn, (G.offl, "bright_red"))
            m = S(f"[{dot} {conn}", "bold", ccol)
            if fresh_s is not None and fresh_s > 15:
                m += S(" STALE]", "bold", "bright_red")
            elif show_clock:
                m += S(" " + time.strftime("%H:%M:%S") + "]",
                       "yellow" if fresh_s is not None and fresh_s > 5 else "dim")
            else:
                m += "]"
            s += "   " + m
        return s

    # the widest variant that still leaves the address and the model their room; the state's long
    # words become its name first (strata S2), then the percent, the phase, the clock — the marker
    # and the STALE never drop
    cands = [mk(False, True, True, True), mk(True, True, False, True),
             mk(True, True, False, False), mk(True, False, False, False)]
    prefix = S("BASALT / MONITOR", "bold", "bright_green")
    url = str(snap.get("url") or "").strip()
    model = str(engine.get("model") or "")
    ctx_max = engine.get("max_context")
    ctx_tail = _knum(ctx_max) if ctx_max else ""
    label = (model + " " + ctx_tail).strip()
    right, room = cands[-1], 0
    for cand in cands:
        r = width - vis(cand) - 2 - vis(prefix)
        if vis(url) + 3 + vis(label) <= r or cand is cands[-1]:
            right, room = cand, r
            break
    if vis(url) + 3 + vis(label) > room:
        # the model name gives way (the context size stays), then the address (strata S2)
        keep = room - vis(url) - 3 - vis(ctx_tail) - 2
        if model and keep >= 6:
            label = clip(model, keep) + (" " + ctx_tail if ctx_tail else "")
        else:
            label = ""
            if vis(url) > room:
                url = clip(url, max(8, room))
    left = prefix + "   " + (S(url, "dim") + ("   " if label else "") +
                             (S(label, "bold") if label else ""))
    line = left + " " * max(2, width - vis(left) - vis(right)) + right
    return padr(clip(line, width) if vis(line) > width else line, width)


def _state_line(snap: dict, width: int) -> str:
    """strata's 'Model state' row: the five states with the current one in brackets, and on the
    right the progress figures ('1,234 / 1,024 tokens · 38%') or the queue count. Basalt's load
    under way reads as its own honest word first; the five follow. strata 0217 item 11: when the
    line is tight the longer words give way, the figures stay."""
    state_word, _ = _state_word(snap)
    live = snap.get("live") or {}
    words = list(STRATA_STATES)
    if state_word == "Loading":
        words = ["Loading"] + words
    left = S("Model state  ", "bold", "bright_green")
    for n in words:
        if n == state_word:
            left += S(f"[{n}]", "bold", _STATE_COLORS.get(n, "white")) + "  "
        else:
            left += S(n, "dim") + "  "
    left = left.rstrip()
    done, total = _progress(snap)
    pctv = (100.0 * done / total) if done is not None and total else None
    if state_word == "Loading" and live.get("load_percent") is not None:
        right_txt = f"loading {live['load_percent']:.0f}%"
    elif pctv is not None:
        right_txt = f"{_tokens(done)} / {_tokens(total)} tokens{G.sep}{pctv:.0f}%"
    elif live.get("queued"):
        right_txt = f"{int(live['queued'])} queued"
    else:
        right_txt = ""
    if right_txt and vis(left) + 2 + vis(right_txt) > width and pctv is not None:
        right_txt = f"{_tokens(done)} / {_tokens(total)}{G.sep}{pctv:.0f}%"
    if right_txt and vis(left) + 2 + vis(right_txt) > width and pctv is not None:
        right_txt = f"{pctv:.0f}%"
    line = left + " " * max(2, width - vis(left) - vis(right_txt)) + S(right_txt, "dim")
    return padr(clip(line, width) if vis(line) > width else line, width)


def _state_bar_line(snap: dict, width: int) -> str:
    """The state progress bar (strata): the running request's read/decode progress, the loading
    percent, or the hollow track at rest. Coloured by the state's own colour; idle's track stays
    the accent's, never 'active green' (Dord's #2)."""
    state_word, _ = _state_word(snap)
    done, total = _progress(snap)
    if done is not None and total:
        frac = done / total
    elif state_word == "Loading":
        lp = (snap.get("live") or {}).get("load_percent")
        frac = lp / 100.0 if lp is not None else None
    else:
        frac = None
    active = state_word in ("Reading", "Generating", "Loading")
    col = _STATE_COLORS.get(state_word, "bright_green") if active else "bright_green"
    return padr(S(bar(frac, width), col), width)


def _footer_line(snap: dict, width: int, note: str | None) -> str:
    bits = ["Ctrl-C to quit",
            "updated " + time.strftime("%H:%M:%S"),
            "source: " + str(snap.get("format") or "json")]
    if note:
        bits.append(note)
    return clip(S(G.sep.join(bits), "bright_black"), width)


# ---- sections -------------------------------------------------------------------------------

# SERVING, PERFORMANCE and HARDWARE are absorbed by the strata top: the head carries the model,
# the state, the phase and the address; the state row and its bar carry the queue and the
# progress; the tiles carry speed (the total, and the prefill mean while reading), load, VRAM,
# temp, power, PCIe, CPU and disk read; the strip keeps the trends. What no tile says — the run's
# best records, the machine facts, a swap under way, pooled replicas — lives in SESSION and
# ENGINE · MODELS below.


def _sec_batching(snap: dict, inner: int, max_lines=None) -> list:
    live, engine = snap.get("live") or {}, snap.get("engine") or {}
    rows = snap.get("slots") or []
    lines = []
    a, t = live.get("slots_active"), live.get("slots_total")
    if a is not None and t:
        lines.append(_lbl("Slots") + S(f"{int(a)}/{int(t)}", "bold") + " occupied")
    counts = {"prefill": 0, "decoding": 0, "idle": 0, "preempted": 0}
    for r in rows:
        st = r.get("state")
        if st in counts:
            counts[st] += 1
    ph = f"read {counts['prefill']}{G.sep}decode {counts['decoding']}{G.sep}idle {counts['idle']}"
    if counts["preempted"]:
        ph += f"{G.sep}preempted {counts['preempted']}"
    lines.append(_lbl("Phases") + ph)
    bits = []
    es, et = engine.get("expert_slots"), engine.get("expert_total")
    if es is not None and et:
        bits.append(f"experts {fmt_int(es)}/{fmt_int(et)}")
    if engine.get("spill_experts"):
        bits.append(f"spill {fmt_int(engine['spill_experts'])}"
                    + (f" ({fmt_bytes(engine['spill_bytes'])})" if engine.get("spill_bytes") else ""))
    if engine.get("quant"):
        bits.append(f"quant {engine['quant']}")
    if bits:
        lines.append(_lbl("Engine") + G.sep.join(bits))
    queue = snap.get("queue") or []
    if queue:
        waits = [x.get("waited_s") for x in queue if x.get("waited_s") is not None]
        oldest = max(waits) if waits else None
        lines.append(_lbl("Oldest") + (f"{oldest:.1f}s waiting" if oldest is not None else G.dash)
                     + f"  {G.sep}{len(queue)} queued")
    return lines[:max_lines] if max_lines is not None else lines


def _sec_session(snap: dict, inner: int, max_lines=None, full: bool = False) -> list:
    totals = snap.get("totals") or {}
    lines = []
    reqs = totals.get("requests")
    since = totals.get("since")
    head = f"Done {fmt_int(reqs)}"
    if since:
        head += f"{G.sep}lifetime {_fmt_dur(time.time() - since)}"
    lines.append(head)
    pt, gen, re_ = totals.get("prompt_tokens"), totals.get("gen_tokens"), totals.get("reused_tokens")
    hit = f"{G.sep}cache-hit {re_ / pt * 100:.0f}%" if re_ and pt else ""
    lines.append(f"Prompt {fmt_int(pt)} tok{hit}")
    lines.append(f"Output {fmt_int(gen)} tok")
    bd, bp = (snap.get("best") or {}).get("decode_tok_s"), (snap.get("best") or {}).get("prefill_tok_s")
    if bd is not None or bp is not None:
        # the run's best records (the old PERFORMANCE panel's Best line): lifetime facts, so they
        # live with the lifetime totals
        lines.append("Best " + (f"{bd:.1f} decode" if bd is not None else f"{G.dash} decode")
                     + G.sep + (f"{bp:.0f} prefill" if bp is not None else f"{G.dash} prefill"))
    if full:
        pm, dm = totals.get("prompt_ms"), totals.get("decode_ms")
        bits = []
        if pm and reqs:
            bits.append(f"avg prompt {pm / reqs / 1000:.1f}s")
        if dm and gen:
            bits.append(f"decode {dm / gen:.1f} ms/tok")
        if bits:
            lines.append("  " + S(G.sep.join(bits), "bright_black"))
    return lines[:max_lines] if max_lines is not None else lines


def _sec_engine(snap: dict, inner: int, max_lines=None, full: bool = False) -> list:
    """Engine facts + the machine facts the old head and HARDWARE panel carried (version, cuda,
    the cpu's name, the clocks) + the router scope the old SERVING panel carried (a swap under
    way, pooled replicas). The panel title adapts to its content (F6): the caller builds
    'ENGINE · MODELS' only when the router lists models."""
    engine = snap.get("engine") or {}
    static = snap.get("static") or {}
    gpus = snap.get("gpus") or []
    lines = []
    if engine.get("error"):
        lines.append(S("error: " + str(engine["error"]), "bright_red"))
    if engine.get("vram_free_mib") is not None:
        lines.append(f"VRAM free {fmt_int(engine['vram_free_mib'])} MiB")
    if full:
        bits = []
        if engine.get("commit"):
            bits.append(str(engine["commit"])[:8])
        if engine.get("spec"):
            bits.append(f"spec {int(engine['spec'])}")
        if engine.get("batch_slots"):
            bits.append(f"{int(engine['batch_slots'])} slots")
        if engine.get("quant"):
            bits.append(str(engine["quant"]))
        if engine.get("kv"):
            bits.append("kv " + str(engine["kv"]))
        if bits:
            lines.append("  " + S(G.sep.join(bits), "bright_black"))
    mach = []
    if engine.get("version"):
        mach.append("v" + str(engine["version"]))
    if static.get("cuda"):
        mach.append("cuda " + str(static["cuda"]))
    cname = (snap.get("cpu") or {}).get("name")
    if cname:
        mach.append(str(cname))
    if gpus:
        if gpus[0].get("sm_clock") is not None:
            mach.append(f"sm {gpus[0]['sm_clock']:.0f}MHz")
        if gpus[0].get("mem_clock") is not None:
            mach.append(f"mem {gpus[0]['mem_clock']:.0f}MHz")
    if mach:
        lines.append("  " + S(clip(G.sep.join(mach), max(0, inner - 2)), "bright_black"))
    swap = snap.get("swap")
    if swap:
        s = S("swap ", "dim") + S(f"{swap.get('from') or '?'} {G.arrow} {swap.get('to') or '?'}", "yellow")
        if swap.get("phase"):
            s += S(f" {swap['phase']}", "bright_black")
        if swap.get("waiting"):
            s += S(f"{G.sep}{int(swap['waiting'])} waiting", "bright_black")
        lines.append(clip(s, max(0, inner)))
    replicas = snap.get("replicas") or []
    if replicas:
        rtxt = G.sep.join(S(f"gpu{r.get('gpu')} {r.get('state') or G.dash}", "bright_black")
                          for r in replicas[:4])
        lines.append(clip(S("replicas ", "dim") + rtxt, max(0, inner)))
    return lines[:max_lines] if max_lines is not None else lines


# The HARDWARE panel is gone: its meters became the tiles (load, VRAM, temp, power, PCIe, CPU,
# disk read) and the Cards strip (two or more cards: one line per card, each with its own link).


def _sec_resources(snap: dict, inner: int, max_lines=None) -> list:
    """The placement map: where each tier's bytes live. VRAM per card (experts / kv / other and
    the card's bus), the RAM expert arena and page cache, and what rests on the SSD (parked
    conversations, expert spill). Load and totals live in HARDWARE; this answers *where*."""
    lines = []
    engine = snap.get("engine") or {}
    gpus = snap.get("gpus") or []
    for g in gpus[:2]:
        vp = g.get("vram_parts") or {}
        loc = f"GPU {g.get('index')}" + (f"{G.sep}{g['bus']}" if g.get("bus") else "")
        head = S("VRAM", "bold", "bright_blue") + "  " + S(loc, "dim")
        parts = [S(k + " ", "dim") + S(fmt_bytes(vp.get(k)), col)
                 for k, col in (("experts", "bright_magenta"), ("kv", "bright_cyan"), ("other", "dim"))
                 if vp.get(k)]
        if parts:
            lines.append(head)
            lines.append("  " + G.sep.join(parts))
        else:
            lines.append(head + S("  no split reading", "bright_black"))
    if len(gpus) > 2:
        lines.append(S(f"+{len(gpus) - 2} more GPUs", "bright_black"))
    es = engine.get("expert_slots")
    if es is not None:
        et = engine.get("expert_total")
        lines.append("  " + S("expert slots ", "dim") + S(fmt_int(es), "bright_magenta")
                     + (S(f" / {fmt_int(et)} cached in VRAM", "dim") if et else S(" cached in VRAM", "dim")))
    rp = (snap.get("ram") or {}).get("parts") or {}
    rparts = [S(k.replace("_", " ") + " ", "dim") + S(fmt_bytes(rp.get(k)), col)
              for k, col in (("experts", "bright_magenta"), ("page_cache", "bright_blue"), ("other", "dim"))
              if rp.get(k)]
    if rparts:
        lines.append(S("RAM", "bold", "bright_green") + "  " + G.sep.join(rparts))
    disk = snap.get("disk") or {}
    rmb, wmb = disk.get("read_mb"), disk.get("write_mb")
    sline = S("SSD", "bold", "bright_yellow") + "  "
    sline += (S(f"{rmb:.1f} MB/s read", "bright_blue") if rmb is not None
              else S(f"read {G.dash}", "bright_black"))
    sline += (S(f"{G.sep}write {wmb:.1f} MB/s", "bright_blue") if wmb is not None
              else S(f"{G.sep}write {G.dash}", "bright_black"))
    lines.append(sline)
    conv = snap.get("conversation") or {}
    parked, cbytes = conv.get("parked"), conv.get("bytes")
    evict, restored = conv.get("evictions"), conv.get("restored")
    bits = []
    if parked is not None:
        bit = S(f"parked {fmt_int(parked)} conv" + ("s" if parked != 1 else ""), "dim")
        if cbytes:
            bit += S(G.sep + fmt_bytes(cbytes), "yellow")
        bits.append(bit)
    if evict:
        bits.append(S(f"evictions {fmt_int(evict)}", "dim"))
    if restored:
        bits.append(S(f"restored {fmt_int(restored)}", "dim"))
    if bits:
        lines.append("  " + G.sep.join(bits))
    sp_e = engine.get("spill_experts")
    if sp_e:
        sp_b = engine.get("spill_bytes")
        lines.append("  " + S("expert spill ", "dim")
                     + S(fmt_int(sp_e) + (f" ({fmt_bytes(sp_b)})" if sp_b else ""), "bright_red"))
    return lines[:max_lines] if max_lines is not None else lines


def _task_row(r: dict, slot_hist: list, width: int, now: float | None = None) -> str:
    """One engine slot's line on the tasks board, in the spirit of the dashboard's Slots tab.
    Optional figures (sparkline, elapsed, ttft, drafts) drop out when the terminal is narrow."""
    sid = r.get("id")
    state = r.get("state") or "idle"
    running = bool(r.get("is_processing"))
    parts = [S(f"#{sid}" if sid is not None else f"#{G.dash}", "bold"),
             S(state, _SLOT_COLORS.get(state, "white"))]
    spent = 2 + sum(vis(p) for p in parts)
    budget = width - 2

    def add(p):
        nonlocal spent
        if spent + 2 + vis(p) <= budget:
            parts.append(p)
            spent += 2 + vis(p)

    if running and state == "decoding":
        tok = r.get("tok_s")
        add(S(f"{tok:6.1f} tok/s", "bright_green") if tok is not None
            else S(f"{G.dash:>6} tok/s", "bright_black"))
        series = slot_hist[sid] if isinstance(sid, int) and 0 <= sid < len(slot_hist) else []
        sp = spark(series, width=14, ramp=G.spark)
        if sp:
            add(S(sp, "bright_green"))
    elif running and state == "prefill":
        add(S("reading ", "bright_cyan")
            + S(f"{_fmt_k(r.get('prefill_done'))}/{_fmt_k(r.get('prompt_tokens'))} tok", "bright_cyan"))
    elif state == "preempted":
        add(S("cells wait in RAM for KV room", "yellow"))
    else:
        # the state chip already carries the word ('idle', 'queued', ...): repeating it is
        # noise — only a held context deserves extra digits
        held = r.get("ctx_used")
        if held:
            add(S(f"holds {_fmt_k(held)} tok", "bright_black"))
    who = G.dot.join(b for b in (r.get("api"), r.get("model")) if b)
    if who:
        # the agent identity outranks the optional figures: clip it into the remaining budget
        room = budget - spent - 2
        if room >= 6:
            add(S(clip(who, room), "dim"))
    if running and state != "preempted":
        gen, mx = r.get("generated"), r.get("max_tokens")
        if gen is not None:
            add(S(f"out {_fmt_k(gen)}" + (f"/{_fmt_k(mx)}" if mx else ""), "dim"))
        cu, nctx = r.get("ctx_used"), r.get("n_ctx")
        if cu is not None:
            add(S(f"ctx {_fmt_k(cu)}" + (f"/{_fmt_k(nctx)}" if nctx else ""), "dim"))
        if now and r.get("started"):
            add(S(_fmt_dur(now - r["started"]), "bright_black"))
        tt = r.get("ttft_s")
        if tt is not None:
            add(S(f"ttft {tt:.2f}s", "bright_black"))
        acc, off = r.get("drafts_accepted"), r.get("drafts_offered")
        if acc and off:
            add(S(f"draft {acc / off * 100:.0f}%", "bright_black"))
    return "  " + "  ".join(parts)


def _sec_tasks(snap: dict, inner: int, cap=None):
    """The parallel-task board: busy slots first, then idle ones, plus the waiting queue.
    `cap` bounds the board's row count (the terminal size decides it, never the live load);
    overflow becomes "+N more" summaries, so the panel height is stable and the columns
    stay balanced. Returns (lines, title)."""
    rows = snap.get("slots") or []
    queue = snap.get("queue") or []
    slot_hist = (snap.get("history") or {}).get("slot_tok_s") or []
    now = time.time()
    busy = [r for r in rows if r.get("is_processing")]
    idle = [r for r in rows if not r.get("is_processing")]
    if cap is None:
        cap = 6
    over_b = len(busy) > cap
    b = max(0, min(len(busy), cap - 1) if over_b else min(len(busy), cap))
    lines = [_task_row(r, slot_hist, inner, now) for r in busy[:b]]
    if over_b:
        lines.append(S(f"+{len(busy) - b} more busy slots", "bright_black"))
    room = cap - len(lines) - (1 if queue else 0)
    over_i = len(idle) > room
    i = max(0, min(len(idle), room - (1 if over_i else 0)))
    lines += [_task_row(r, slot_hist, inner, now) for r in idle[:i]]
    if over_i and len(lines) < cap:
        lines.append(S(f"+{len(idle) - i} more idle slots", "bright_black"))
    if queue and len(lines) < cap:
        qbits = []
        for q in queue[:4]:
            who = G.dot.join(b for b in (q.get("api"), q.get("model")) if b) or "request"
            bit = S(who, "dim")
            if q.get("prompt_tokens") is not None:
                bit += S(" " + _fmt_k(q["prompt_tokens"]) + " tok", "bright_black")
            if q.get("waited_s") is not None:
                bit += S(f" ({q['waited_s']:.1f}s)", "bright_black")
            qbits.append(bit)
        more = S(f" +{len(queue) - 4} more", "bright_black") if len(queue) > 4 else ""
        lines.append("  " + S("queue ", "dim") + "  ".join(qbits) + more)
    live = snap.get("live") or {}
    total = live.get("slots_total") or len(rows) or None
    title = "TASKS"
    if total:
        title += f"{G.sep}{len(busy)}/{int(total)} slots"
    if queue:
        title += f"{G.sep}{len(queue)} waiting"
    return lines, title


def _sec_models(snap: dict, inner: int, max_lines=None) -> list:
    """The router's models: what is loaded, asleep, and at which context size. This is
    configuration, not load: stable rows that also give the left column something to grow
    into when the terminal is tall."""
    models = snap.get("models") or []
    lines = []
    for m in models[:4]:
        mid = str(m.get("id") or G.dash)
        st = str(m.get("status") or ("asleep" if m.get("asleep") else G.dash))
        col = "bright_green" if st == "loaded" else "yellow" if st == "asleep" else "dim"
        line = S(clip(mid, max(8, inner - 16)), "bright_white") + "  " + S(st, col)
        nctx = m.get("n_ctx")
        if nctx:
            line += S(f"  ctx {_fmt_k(nctx)}", "dim")
        lines.append(line)
    if len(models) > 4:
        lines.append(S(f"+{len(models) - 4} more models", "bright_black"))
    return lines[:max_lines] if max_lines is not None else lines


def _req_status(r: dict) -> str:
    """strata's status words: Done / Error / Stopped (the raw state key colours the cell)."""
    st = str(r.get("state") or "")
    return {"done": "Done", "error": "Error", "stopped": "Stopped"}.get(st, st.title() or G.dash)


def _requests_block(snap: dict, right_w: int, cap=None) -> list:
    """strata's bottom-right table: TIME STATUS PROMPT REUSED OUTPUT TOK/S DURATION. A narrow
    right side gets strata's narrow columns (TIME STATE IN OUT TOK/S DUR — REUSED and the long
    headers give way, every cell stays whole). Numeric columns are right-aligned so the values
    form columns (Dord's #3), in strata's own cell formats (comma tokens, '14.0 s'). The request
    id and slot are not strata's columns: the slot lives live in TASKS, and --json carries every
    field. A shared path is printed once in the title (round 1's rule)."""
    if cap == 0:
        return []
    reqs = snap.get("requests") or []
    title = S("Recent requests", "bold", "bright_green")
    if reqs:
        paths = {str(r.get("path")) for r in reqs if r.get("path")}
        if len(paths) == 1:
            room = right_w - vis(title) - 3
            if room >= 8:
                title += S(f" {G.dot} " + clip(next(iter(paths)), room), "dim")
    if not reqs:
        if snap.get("format") == "json":
            return [title, S("No requests yet", "bright_black")]
        return [title]
    stamps = [time.strftime("%H:%M:%S", time.localtime(r["time"])) if r.get("time") else G.dash
              for r in reqs]
    statuses = [_req_status(r) for r in reqs]
    st_keys = [str(r.get("state") or "") for r in reqs]
    prompts = [_tokens(r.get("prompt_tokens")) for r in reqs]
    reuse = [_tokens(r.get("reused")) for r in reqs]
    outs = [_tokens(r.get("output_tokens")) for r in reqs]
    tpss = [_fmt(r.get("tok_s"), 1) for r in reqs]
    durs = [_fmt(r.get("duration_s"), 1, " s") for r in reqs]
    has_tok = [r.get("tok_s") is not None for r in reqs]
    if right_w >= 55:
        cols = [("TIME", stamps, "left", 8, "dim"), ("STATUS", statuses, "left", 7, "state"),
                ("PROMPT", prompts, "right", 8, None), ("REUSED", reuse, "right", 8, None),
                ("OUTPUT", outs, "right", 8, None), ("TOK/S", tpss, "right", 6, "tok"),
                ("DURATION", durs, "right", 8, "dim")]
    else:
        cols = [("TIME", stamps, "left", 8, "dim"), ("STATE", statuses, "left", 7, "state"),
                ("IN", prompts, "right", 7, None), ("OUT", outs, "right", 7, None),
                ("TOK/S", tpss, "right", 5, "tok"), ("DUR", durs, "right", 6, "dim")]
    sized = [(h, c, j, min(cap_w, max([vis(h)] + [vis(x) for x in c])), kind)
             for h, c, j, cap_w, kind in cols]
    lines = [title]
    hdr = []
    for h, _, j, wcol, _ in sized:
        hdr.append(padr(S(h, "bright_black"), wcol) if j == "left"
                   else padl(S(h, "bright_black"), wcol))
    lines.append(" ".join(hdr))
    body = reqs if cap is None else reqs[:max(1, cap)]
    n = len(body)
    for i in range(n):
        row = []
        for h, cells, j, wcol, kind in sized:
            c = cells[i]
            if kind == "state":
                c = S(c, _REQ_COLORS.get(st_keys[i], "white"))
            elif kind == "tok":
                c = S(c, "bright_green" if has_tok[i] else "dim")
            elif kind == "dim":
                c = S(c, "dim")
            row.append(padr(c, wcol) if j == "left" else padl(c, wcol))
        lines.append(" ".join(row))
    if cap is not None and len(reqs) > n:
        lines.append(S(f"+{len(reqs) - n} more", "bright_black"))
    return [clip(l, right_w) for l in lines]


def _bars_block(snap: dict, left_w: int, cfg: dict) -> list:
    """strata's bottom-left bars: Context fill, Experts in VRAM, System RAM — plus basalt's own
    'Experts in RAM' (the essential list; basalt splits used RAM into the engine's expert tier,
    so the figure is real, and its share is against the system RAM). The count is the terminal's
    to trim (cfg 'bars'), never the load's: 4 keeps all, 3 drops the RAM tier, 2 keeps context
    and system RAM. Colours: the context/experts tiers keep their magenta identity, the RAM tier
    blue, and the System RAM bar speaks Dord's bands (>85 red, 70-85 yellow, else the accent —
    strata's own 90% red line folds into the same language)."""
    engine = snap.get("engine") or {}
    gpus = snap.get("gpus") or []
    ram = snap.get("ram") or {}
    n = int(cfg.get("bars", 4) or 0)
    used_ctx, ctx_max = _context_used(snap)
    frac_ctx = (used_ctx / ctx_max) if used_ctx is not None and ctx_max else None
    es, et = engine.get("expert_slots"), engine.get("expert_total")
    vp_sum = sum(((g.get("vram_parts") or {}).get("experts")) or 0 for g in gpus)
    exp_gb = gib(vp_sum) if vp_sum else None
    ram_used, ram_total = ram.get("used"), ram.get("total")
    ru, rt = gib(ram_used), gib(ram_total)
    ram_frac = (ram_used / ram_total) if ram_used is not None and ram_total else None
    rf = pct(ram_used, ram_total)
    ram_col = (("bright_red" if rf > 85 else "yellow" if rf >= 70 else "bright_green")
               if rf is not None else "bright_green")
    exp_ram = (ram.get("parts") or {}).get("experts")
    exp_ram_gb = gib(exp_ram) if exp_ram is not None else None
    exp_ram_frac = (exp_ram_gb / rt) if exp_ram_gb is not None and rt else None
    all_bars = [
        ("Context fill",
         f"{_knum(used_ctx)} / {_knum(ctx_max)}"
         + (f"  {frac_ctx * 100:.0f}%" if frac_ctx is not None else ""),
         frac_ctx, "bright_magenta", True),
        ("Experts in VRAM",
         _tokens(es) + (f" {G.dot} {exp_gb:.1f} GB" if exp_gb is not None else ""),
         (es / et) if es is not None and et else None, "bright_magenta", False),
        ("Experts in RAM", f"{exp_ram_gb:.1f} GB" if exp_ram_gb is not None else G.dash,
         exp_ram_frac, "bright_blue", False),
        ("System RAM", f"{_fmt(ru, 1)} / {_fmt(rt, 0)} GB", ram_frac, ram_col, False),
    ]
    sel = {4: all_bars, 3: [all_bars[0], all_bars[1], all_bars[3]],
           2: [all_bars[0], all_bars[3]], 1: [all_bars[0]]}.get(n, all_bars if n >= 4 else [])
    out = []
    for label, val, frac, col, bold in sel:
        lab = S(padr(label, 16), "bold", "bright_green") if bold else S(padr(label, 16))
        val = S(clip(val, max(0, left_w - 17)), "dim")
        out.append(padr(lab + " " + val, left_w))
        out.append(padr(S(bar(frac, left_w), col), left_w))
    return out


def _bottom_block(snap: dict, width: int, cfg: dict) -> list:
    """strata's bottom: the bars on the left, the requests table on the right (strata's grid
    pads the gap by 3 cells). When the right side is too narrow for even the short table the two
    stack — a fixed rule by width, never by load."""
    left_w = max(32, width * 2 // 5)
    gap = 3
    right_w = width - left_w - gap
    bars = _bars_block(snap, left_w, cfg)
    if right_w >= 41:
        req = _requests_block(snap, right_w, cfg.get("req"))
        h = max(len(bars), len(req))
        out = []
        for i in range(h):
            b = bars[i] if i < len(bars) else ""
            r = req[i] if i < len(req) else ""
            out.append(padr(b, left_w) + " " * gap + padr(r, right_w))
        return [padr(l, width) for l in out]
    req = _requests_block(snap, width, cfg.get("req"))
    return [padr(b, width) for b in bars] + [padr(r, width) for r in req]


# The router scope moved into the panels: the MODELS rows of ENGINE · MODELS list every configured
# model (with its status and context), and a swap under way or pooled replicas are lines of
# _sec_engine. A single model serving with nothing moving shows nothing extra, as before.


# ---- composition ------------------------------------------------------------------------------

def _layout(snap: dict, width: int, cfg: dict, sizes: dict | None = None) -> list:
    """Assemble the screen: the strata top (head, strip, rule, state row + bar, tiles, cards
    strip), the panel stacks, strata's bottom (bars | requests) and the footer. The panel set
    depends on the terminal size only, never on the live load: the ladder in render_lines picks
    the caps and every overflow becomes a '+N more' summary. When `sizes` is given, the left/right
    stack heights are reported in it (column balancing)."""
    note = cfg.get("note")
    top = [_head_line(snap, width, cfg.get("fresh_s"), cfg.get("conn"))]
    if cfg.get("strip", True):
        top.append(padr(_strip_line(snap, width), width))
    if cfg.get("rule", True):
        top.append(S(G.h * width, "dim"))
    top.append(_state_line(snap, width))
    if cfg.get("state_bar", True):
        top.append(_state_bar_line(snap, width))
    if cfg.get("top_gap", True):
        top.append(" " * width)      # the gap keeps the frame's one-width contract
    top += _tiles_grid(snap, width, cfg)
    if len(snap.get("gpus") or []) >= 2 and cfg.get("cards", True):
        top += _cards_strip(snap, width)
    two = width >= 112
    if two:
        # lw + gap(1) + rw must sum to `width`, or the body sits 2 cells narrower than the
        # top/bottom/footer and every edge zig-zags
        lw = (width - 1) * 3 // 7
        rw = width - 1 - lw
    else:
        lw = rw = width
    li, ri = lw - 4, rw - 4
    batch = _sec_batching(snap, li, cfg.get("batch"))
    sess = _sec_session(snap, li, cfg.get("sess"), full=bool(cfg.get("sess_full", False)))
    engp = _sec_engine(snap, li, cfg.get("eng"), full=bool(cfg.get("eng_full", False)))
    mods = _sec_models(snap, li, cfg.get("mods"))
    # Round 2 (#4): ENGINE and MODELS are one panel — two boxes cost four border lines
    # for what fits in three rows; the merge gives the rows back to the stacks.
    # F6: the title adapts to the content — a router without models shows engine facts
    # only. Model presence is router config, not live load, so the title is stable.
    engmods = engp + mods
    engmods_title = ("ENGINE " + G.dot + " MODELS") if mods else "ENGINE"
    res = _sec_resources(snap, ri, cfg.get("res"))
    tasks, tasks_title = _sec_tasks(snap, ri, cfg.get("tasks_cap"))
    if two:
        left = (_panel("BATCHING / PARALLEL", batch, lw)
                + (_panel(engmods_title, engmods, lw) if engmods else [])
                + _panel("SESSION", sess, lw))
        right = (_panel("RESOURCES " + G.dot + " LOCATION", res, rw)
                 + _panel(tasks_title, tasks, rw))
        if sizes is not None:
            sizes["lh"], sizes["rh"] = len(left), len(right)
        body = _join_columns(left, right, lw, rw)
    else:
        body = (_panel(tasks_title, tasks, width)
                + _panel("RESOURCES " + G.dot + " LOCATION", res, width)
                + _panel("BATCHING / PARALLEL", batch, width)
                + _panel("SESSION", sess, width)
                + (_panel(engmods_title, engmods, width) if engmods else []))
    bottom = _bottom_block(snap, width, cfg)
    return top + body + bottom + [padr(_footer_line(snap, width, note), width)]


def render_lines(snap: dict, width: int, height: int | None = None,
                 note: str | None = None, fit: bool = True,
                 fresh_s: float | None = None, conn: str | None = None) -> list:
    """The screen as a list of lines. With `fit` and `height`, the frame is picked from a
    fixed ladder of caps and any leftover height is filled with extra content, so the panel set
    depends on the terminal size and never jumps with live load: the TASKS board is capped by
    size and its overflow becomes "+N more" summaries. The ladder trims from the bottom up —
    request rows, then the panels — and only then degrades the strata top (gap, tile sparklines,
    rule, strip, state bar, cards strip, bars), each step a fixed rule by size. A frame taller
    than the screen scrolls on every redraw, and that scrolling is the flicker.
    `conn`/`fresh_s` feed the head's freshness marker (live/poll/offline + data age)."""
    width = max(60, width)
    base_cfg = {"note": note, "tasks_cap": None, "req": 6, "bars": 4, "batch": None,
                "sess": None, "eng": None, "mods": None, "res": None,
                "sess_full": False, "eng_full": False, "top_gap": True, "tile_spark": True,
                "rule": True, "strip": True, "state_bar": True, "cards": True,
                "fresh_s": fresh_s, "conn": conn}
    if not (fit and height):
        return _layout(snap, width, base_cfg)
    budget = max(14, height)
    f0 = max(4, min(16, budget // 3))
    base_cfg["tasks_cap"] = f0
    lines = _layout(snap, width, base_cfg)
    if len(lines) <= budget:
        return _fill(snap, width, budget, base_cfg, lines)
    bare = dict(base_cfg, top_gap=False, tile_spark=False, rule=False, strip=False,
                state_bar=False, cards=False)
    # the ladder trims in a fixed order by size: the per-card strip first (its figures
    # live in the tiles), then the cheap top decorations (gap, rule, sparklines, strip,
    # state bar), then the request rows, then the boards. Judgment call (F7): at narrow
    # widths the requests table is the first content to go — TASKS keeps the live
    # per-slot state, the table is history, and --json carries every field. The signal
    # rows (head, state) and the bars always survive; the deep rungs keep a minimal
    # SESSION so the left column is never empty (F8).
    deco = dict(cards=False, top_gap=False, rule=False, tile_spark=False)
    ladder = (
        dict(base_cfg, cards=False),
        dict(base_cfg, cards=False, top_gap=False),
        dict(base_cfg, **{**deco, "rule": False}),
        dict(base_cfg, **deco),
        dict(base_cfg, **{**deco, "strip": False}),
        dict(base_cfg, **{**deco, "strip": False, "state_bar": False}),
        dict(base_cfg, **{**deco, "strip": False, "state_bar": False, "req": 4}),
        dict(base_cfg, **{**deco, "strip": False, "state_bar": False, "req": 2,
                          "tasks_cap": max(3, f0 - 2), "bars": 3}),
        dict(base_cfg, **{**deco, "strip": False, "state_bar": False, "req": 0,
                          "tasks_cap": max(3, f0 - 4), "batch": 2, "res": 4, "bars": 3}),
        dict(base_cfg, **{**deco, "strip": False, "state_bar": False, "req": 0,
                          "tasks_cap": 4, "batch": 2, "res": 4, "eng": 0, "mods": 0,
                          "bars": 2}),
        dict(base_cfg, **{**deco, "strip": False, "state_bar": False, "req": 0,
                          "tasks_cap": 3, "batch": 1, "res": 3, "eng": 0, "mods": 0,
                          "bars": 2}),
        dict(base_cfg, **{**deco, "strip": False, "state_bar": False, "req": 0,
                          "tasks_cap": 2, "batch": 0, "sess": 1, "res": 2, "eng": 0,
                          "mods": 0, "bars": 1}),
        dict(bare, req=0, tasks_cap=2, batch=0, sess=1, res=2),
        dict(bare, req=0, tasks_cap=1, batch=0, sess=1, res=0, eng=0, mods=0, bars=2),
    )
    chosen = base_cfg
    for over in ladder:
        if len(lines) <= budget:
            break
        chosen = over
        lines = _layout(snap, width, over)
    if len(lines) > budget:            # last resort: never exceed the screen
        return lines[:budget - 1] + [padr(_footer_line(snap, width, note), width)]
    if len(lines) < budget:            # the ladder trimmed to fit; spend the leftover
        return _fill(snap, width, budget, chosen, lines)
    return lines


def _fill(snap: dict, width: int, budget: int, cfg: dict, lines: list) -> list:
    """Spend leftover terminal height: session averages and engine facts first (left
    column), then a taller TASKS board (right column), so the screen is filled without
    one stack towering over the other. A left-column addition counts even when the frame
    height cannot grow: it still shrinks the blank space under the shorter stack."""
    def measure(c):
        sizes = {}
        n = len(_layout(snap, width, c, sizes))
        return n, sizes.get("lh", 0), sizes.get("rh", 0)

    n, lh, rh = measure(cfg)
    for key in ("sess_full", "eng_full"):
        if n >= budget:
            break
        cand = dict(cfg)
        cand[key] = True
        n2, lh2, rh2 = measure(cand)
        if n2 <= budget and (n2 > n or lh2 > lh):
            cfg, n, lh, rh = cand, n2, lh2, rh2
    for k in range((cfg.get("tasks_cap") or 6) + 1, 17):
        if n >= budget:
            break
        cand = dict(cfg, tasks_cap=k)
        n2, lh2, rh2 = measure(cand)
        if n2 > budget or rh2 > lh2 + 3:
            break
        if not (n2 > n or rh2 > rh):
            break
        cfg, n, lh, rh = cand, n2, lh2, rh2
    return _layout(snap, width, cfg)


def render(snap: dict, width: int, note: str | None = None,
           fresh_s: float | None = None, conn: str | None = None) -> str:
    """One full frame as text (unfitted: --once and redirected output keep everything)."""
    return "\n".join(render_lines(snap, width, note=note, fit=False,
                                  fresh_s=fresh_s, conn=conn))


class Painter:
    """Flicker-free terminal painting: the cursor hides while running, each frame is a
    single write (home + frame + erase-to-end-of-screen), identical frames are skipped,
    and cursor/colors are restored on exit. The old per-frame full-screen clear is what
    made the screen flash."""

    def __init__(self):
        try:
            self.tty = sys.stdout.isatty()
        except Exception:
            self.tty = False
        self.last = None

    def begin(self) -> None:
        if self.tty:
            sys.stdout.write("\x1b[?25l\x1b[2J")   # hide the cursor; clear once
            sys.stdout.flush()

    def paint(self, frame: str) -> None:
        if self.tty:
            if frame == self.last:
                return                              # nothing changed: nothing to redraw
            self.last = frame
            sys.stdout.write("\x1b[H" + frame + "\x1b[J")
        else:
            sys.stdout.write(frame + "\n")          # logs keep every frame
        sys.stdout.flush()

    def end(self) -> None:
        if self.tty:
            sys.stdout.write("\x1b[?25h\x1b[0m\n")
            sys.stdout.flush()


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------

def make_snapshot(base, api_key, model, timeout, prometheus, hist):
    body, ctype = fetch(base, api_key, model, timeout, prometheus=prometheus)
    # Parse Prometheus text when the user asked for it, or when the server sent it anyway
    # (auto-detect). Otherwise Basalt's rich JSON.
    if prometheus or looks_prometheus(ctype, body):
        snap = parse_prometheus(body.decode("utf-8", "replace"), base, hist)
    else:
        try:
            data = json.loads(body.decode("utf-8", "replace"))
        except json.JSONDecodeError as e:
            raise MonitorError(f"server returned neither Basalt JSON nor Prometheus text: {e}")
        if not isinstance(data, dict):
            raise MonitorError("unexpected /metrics payload (not an object)")
        snap = parse_json(data, base)
    return snap


def watch(args, base: str, size_fn, hist) -> None:
    """Watch mode. Follows Basalt's pushed state stream — the feed the web dashboard reads —
    which carries the per-slot task rows, falling back to polling /metrics when the stream is
    unavailable (older server, proxy, wrong key). Frames fit the terminal and paint without
    flicker; raises KeyboardInterrupt to quit."""
    interval = max(0.05, args.interval)
    painter = Painter()
    painter.begin()
    try:
        def draw_error(err: str, note: str) -> None:
            painter.paint("\n".join([S("BASALT / MONITOR", "bold", "bright_green"),
                                     S("  ! " + err, "bright_red"),
                                     S("  " + note, "bright_black")]))

        def poll(note):
            last_fetch = None
            while True:
                width, height = size_fn()
                try:
                    snap = make_snapshot(base, args.api_key, args.model, args.timeout, args.prometheus, hist)
                except MonitorError as e:
                    draw_error(str(e), f"retrying every {interval:g}s{G.sep}Ctrl-C to quit")
                    time.sleep(interval)
                    continue
                mono = time.monotonic()
                age = 0.0 if last_fetch is None else mono - last_fetch
                last_fetch = mono
                painter.paint("\n".join(render_lines(snap, width, height, note=note, fit=True,
                                                     conn="poll", fresh_s=age)))
                time.sleep(interval)

        use_stream = not args.no_stream and not args.model and not args.prometheus
        if not use_stream:
            poll(None)
            return
        # The stream: reconnect a few times, then settle on polling so the monitor never goes dark.
        fails = 0
        last_draw = 0.0
        bad_frames = 0
        while fails < 3:
            try:
                for data in sse_frames(base, args.api_key, max(args.timeout, 15.0)):
                    if not isinstance(data, dict):
                        bad_frames += 1
                        if bad_frames >= 3:
                            raise MonitorError("state stream frames are not Basalt JSON objects")
                        continue
                    bad_frames = 0
                    try:
                        snap = parse_json(data, base)
                    except Exception:                                    # one malformed frame: skip it
                        continue
                    now = time.monotonic()
                    if now - last_draw >= 0.25:     # a busy server can push ~10 frames/s; redraw at ~4/s
                        width, height = size_fn()
                        age = 0.0 if last_draw == 0.0 else now - last_draw
                        painter.paint("\n".join(render_lines(snap, width, height, fit=True,
                                                             conn="live", fresh_s=age)))
                        last_draw = now
                raise MonitorError("state stream closed by the server")
            except KeyboardInterrupt:
                raise
            except MonitorError as e:
                fails += 1
                if fails >= 3:
                    draw_error(str(e), f"falling back to /metrics polling every {interval:g}s{G.sep}Ctrl-C to quit")
                    break
                draw_error(str(e), f"state stream: retrying in {interval:g}s{G.sep}Ctrl-C to quit")
                time.sleep(interval)
        poll(f"stream unavailable{G.sep}polling /metrics")
    finally:
        painter.end()


def main(argv=None) -> int:
    global S, G
    ap = argparse.ArgumentParser(prog="basalt-monitor", description="Faithful CLI resource monitor for a Basalt inference server.")
    ap.add_argument("url_pos", nargs="?", default=None, metavar="URL",
                    help="Basalt server base URL (positional; wins over --url)")
    ap.add_argument("--url", dest="url_opt", default=os.environ.get("BASEALT_URL", "http://127.0.0.1:8080"),
                    help="Basalt server base URL (default http://127.0.0.1:8080 or $BASEALT_URL)")
    ap.add_argument("--api-key", default=os.environ.get("BASEALT_API_KEY"),
                    help="API key if the server requires one (or set $BASEALT_API_KEY)")
    ap.add_argument("--model", default=None, help="pin one model's service (?model=NAME); polls instead of the state stream")
    ap.add_argument("--interval", type=float, default=1.0, help="refresh seconds in watch mode (default 1.0)")
    ap.add_argument("--once", action="store_true",
                    help="take a single snapshot and exit (prefers a state-stream frame, so the TASKS board shows)")
    ap.add_argument("--json", action="store_true", help="print the parsed snapshot as JSON and exit (implies --once)")
    ap.add_argument("--prometheus", action="store_true", help="read the Prometheus basalt_* format instead of JSON")
    ap.add_argument("--no-stream", action="store_true",
                    help="poll /metrics instead of following the pushed state stream (/api/state/stream)")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI color")
    ap.add_argument("--color", action="store_true", help="force ANSI color on")
    ap.add_argument("--ascii", action="store_true",
                    help="ASCII glyphs and borders (legacy consoles that cannot show Unicode)")
    ap.add_argument("--width", type=int, default=0, help="render width (default: terminal width, capped at 160)")
    ap.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout seconds (default 5)")
    args = ap.parse_args(argv)

    _enable_windows_ansi()
    _stdout_utf8()
    forced = True if args.color else (False if args.no_color else None)
    S = Style(_color_enabled(forced))

    import shutil

    def size_fn():
        t = shutil.get_terminal_size((100, 30))
        w = args.width if args.width > 0 else max(60, min(t.columns, 160))
        return w, t.lines

    ascii_mode = bool(args.ascii) or os.environ.get("MONITOR_GLYPHS", "").strip().lower() in ("ascii", "legacy")
    if not ascii_mode:
        try:
            "╭─│╰╯█░▁▂▃▄▅▆▇·—".encode(sys.stdout.encoding or "utf-8")
        except (LookupError, UnicodeEncodeError):
            ascii_mode = True
    G = _Glyphs(ascii_mode)
    width, _height = size_fn()

    hist = PrometheusHistory()
    base = args.url_pos or args.url_opt

    if args.json:
        try:
            snap = make_snapshot(base, args.api_key, args.model, args.timeout, args.prometheus, hist)
        except MonitorError as e:
            print(json.dumps({"error": str(e)}), file=sys.stderr)
            return 2
        print(json.dumps(snap, indent=2, ensure_ascii=False, default=str))
        return 0

    if args.once:
        snap = None
        if not args.prometheus and not args.model and not args.no_stream:
            # one frame off the state stream carries the per-slot task rows plain /metrics does not
            try:
                first = next(sse_frames(base, args.api_key, min(args.timeout, 3.0)))
                if isinstance(first, dict):
                    snap = parse_json(first, base)
            except (MonitorError, StopIteration):
                snap = None
        if snap is None:
            try:
                snap = make_snapshot(base, args.api_key, args.model, args.timeout, args.prometheus, hist)
            except MonitorError as e:
                print(S(f"error: {e}", "bright_red"), file=sys.stderr)
                return 2
        print(render(snap, width))
        return 0

    # watch mode
    try:
        watch(args, base, size_fn, hist)
    except KeyboardInterrupt:
        return 0          # the painter already restored the cursor and colors
    return 0


if __name__ == "__main__":
    raise SystemExit(main())