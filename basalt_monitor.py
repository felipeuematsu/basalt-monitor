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
    return plain[: max(0, width - 1)] + "…"


# ---------------------------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------------------------

_GIB = 1024.0 ** 3
_MIB = 1024.0 ** 2


def fmt_bytes(n) -> str:
    if n is None:
        return "—"
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "—"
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
        return "—"
    try:
        return f"{float(v):.{nd}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def fmt_int(v) -> str:
    if v is None:
        return "—"
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return "—"


_SPARK_RAMPS = "▁▂▃▄▅▆▇█"


def spark(values, width: int | None = None, lo: float | None = None, hi: float | None = None) -> str:
    """A unicode sparkline over *values*. Normalises by min/max unless lo/hi given."""
    vals = [v for v in (values or []) if isinstance(v, (int, float))]
    if not vals:
        return ""
    if width is not None:
        vals = vals[-width:]
    vmin = lo if lo is not None else min(vals)
    vmax = hi if hi is not None else max(vals)
    if vmax <= vmin:
        mid = _SPARK_RAMPS[len(_SPARK_RAMPS) // 2]
        return mid * len(vals)
    span = vmax - vmin
    out = []
    for v in vals:
        idx = int((v - vmin) / span * (len(_SPARK_RAMPS) - 1))
        out.append(_SPARK_RAMPS[max(0, min(len(_SPARK_RAMPS) - 1, idx))])
    return "".join(out)


def bar(frac, width: int, fill: str = "█", empty: str = "░") -> str:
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
    return {
        "generating": "bright_green", "reading": "bright_cyan", "idle": "green",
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

    # ---- GPU cards (Basalt nests each card under hardware.gpus; name lives in hardware_static) ----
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
    disk = {"read_mb": _num(hw.get("disk_read_mb"))}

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
    }

    # ---- engine facts ----
    spill = engine.get("spill")
    spill_experts = spill_bytes = None
    if isinstance(spill, dict):
        spill_experts = _num(spill.get("experts"))
        spill_bytes = _num(spill.get("bytes"))
    elif isinstance(spill, (int, float)):
        spill_experts = float(spill)
    engine_out = {
        "model": engine.get("model"),
        "max_context": _num(engine.get("max_context")),
        "expert_slots": _num(engine.get("expert_slots")),
        "expert_total": _num(engine.get("expert_total")),
        "spill_experts": spill_experts,
        "spill_bytes": spill_bytes,
        "error": engine.get("error") or None,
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
        state = "error" if r.get("error") else ("done" if finish in ("stop", "length", "tool_calls", None) else str(finish))
        tok_s = _num(r.get("decode_tok_s"))
        if tok_s is None:
            out, ms = _num(r.get("output_tokens")), _num(r.get("decode_ms"))
            tok_s = round(out / (ms / 1000.0), 1) if out and ms else None
        requests.append({
            "time": _num(r.get("time")),
            "state": state,
            "path": r.get("path"),
            "prompt_tokens": _num(r.get("prompt_tokens")),
            "reused": _num(r.get("reused")),
            "output_tokens": _num(r.get("output_tokens")),
            "tok_s": tok_s,
            "duration_s": _num(r.get("duration_s")),
        })

    totals_out = {
        "requests": _num(totals.get("requests")),
        "prompt_tokens": _num(totals.get("prompt")),
        "gen_tokens": _num(totals.get("written")),
        "reused_tokens": _num(totals.get("reused")),
        "prompt_ms": _num(totals.get("prompt_ms")),
        "decode_ms": _num(totals.get("decode_ms")),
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
# rendering
# ---------------------------------------------------------------------------------------------

def _hr(width: int, title: str | None = None, color: str = "bright_black") -> str:
    if not title:
        return S("─" * width, color)
    label = f" {title} "
    fill = width - vis(label)
    if fill < 0:
        fill = 0
    return S("─", color) + S(label, "bold", "cyan") + S("─" * fill, color)


def _fmt_k(n) -> str:
    """A compact token count: 942, 3.2k, 1.4M."""
    if n is None:
        return "—"
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "—"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return f"{n:.0f}"


_SLOT_COLORS = {"decoding": "bright_green", "prefill": "bright_cyan",
                "idle": "bright_black", "preempted": "yellow"}


def _task_row(r: dict, slot_hist: list, width: int) -> str:
    """One engine slot's line on the tasks board, in the spirit of the dashboard's Slots tab.
    Optional figures (sparkline, ttft, drafts) drop out when the terminal is narrow."""
    sid = r.get("id")
    state = r.get("state") or "idle"
    running = bool(r.get("is_processing"))
    parts = [S(f"#{sid}" if sid is not None else "#—", "bold"), S(state, _SLOT_COLORS.get(state, "white"))]
    spent = 2 + sum(vis(p) for p in parts)
    budget = width - 2

    def add(p):
        nonlocal spent
        if spent + 2 + vis(p) <= budget:
            parts.append(p)
            spent += 2 + vis(p)

    if running and state == "decoding":
        tok = r.get("tok_s")
        add(S(f"{tok:6.1f} tok/s", "bright_green") if tok is not None else S("     —   tok/s", "bright_black"))
        series = slot_hist[sid] if isinstance(sid, int) and 0 <= sid < len(slot_hist) else []
        sp = spark(series, width=14)
        if sp:
            add(S(sp, "bright_green"))
    elif running and state == "prefill":
        add(S("reading ", "bright_cyan")
            + S(f"{_fmt_k(r.get('prefill_done'))}/{_fmt_k(r.get('prompt_tokens'))} tok", "bright_cyan"))
    elif state == "preempted":
        add(S("cells wait in RAM for KV room", "yellow"))
    else:
        held = r.get("ctx_used")
        add(S(f"idle, holds {_fmt_k(held)} tok" if held else "idle", "bright_black"))
    who = "·".join(b for b in (r.get("api"), r.get("model")) if b)
    if who:
        add(S(who, "dim"))
    if running and state != "preempted":
        gen, mx = r.get("generated"), r.get("max_tokens")
        if gen is not None:
            add(S(f"out {_fmt_k(gen)}" + (f"/{_fmt_k(mx)}" if mx else ""), "dim"))
        cu, nctx = r.get("ctx_used"), r.get("n_ctx")
        if cu is not None and state != "preempted":
            add(S(f"ctx {_fmt_k(cu)}" + (f"/{_fmt_k(nctx)}" if nctx else ""), "dim"))
        tt = r.get("ttft_s")
        if tt is not None:
            add(S(f"ttft {tt:.2f}s", "bright_black"))
        acc, off = r.get("drafts_accepted"), r.get("drafts_offered")
        if acc and off:
            add(S(f"draft {acc / off * 100:.0f}%", "bright_black"))
    return "  " + "  ".join(parts)


def render_tasks(snap: dict, width: int) -> list[str]:
    """The parallel-task board: one row per engine slot (the dashboard's Slots tab) plus the waiting
    queue. Plain /metrics polling carries no per-slot rows, so with nothing to show the section
    stays out of the way and SERVING's summary line speaks for itself."""
    rows = snap.get("slots") or []
    queue = snap.get("queue") or []
    if not rows and not queue:
        return []
    live = snap["live"]
    busy = sum(1 for r in rows if r.get("is_processing"))
    total = live.get("slots_total") or len(rows) or None
    title = "TASKS"
    if total:
        title += f" · {busy}/{int(total)} slots"
    if queue:
        title += f" · {len(queue)} waiting"
    lines = [_hr(width, title)]
    slot_hist = (snap.get("history") or {}).get("slot_tok_s") or []
    for r in rows:
        lines.append(padr(_task_row(r, slot_hist, width), width))
    if queue:
        qbits = []
        for q in queue[:4]:
            who = "·".join(b for b in (q.get("api"), q.get("model")) if b) or "request"
            bit = S(who, "dim")
            if q.get("prompt_tokens") is not None:
                bit += S(" " + _fmt_k(q["prompt_tokens"]) + " tok", "bright_black")
            if q.get("waited_s") is not None:
                bit += S(f" ({q['waited_s']:.1f}s)", "bright_black")
            qbits.append(bit)
        more = S(f" +{len(queue) - 4} more", "bright_black") if len(queue) > 4 else ""
        lines.append(padr("  " + S("queue ", "dim") + "  ".join(qbits) + more, width))
    return lines


def _scope_bits(snap: dict, width: int) -> str:
    """One line for the router scope: every configured model when there is more than one,
    a swap under way, pooled replicas. Empty when a single model serves and nothing is moving."""
    bits = []
    models = snap.get("models") or []
    shown = snap["engine"].get("model")
    if len(models) > 1:
        mtxt = []
        for m in models[:4]:
            name = m.get("id") or "—"
            if name == shown:
                mtxt.append(S(name + " (shown)", "bold"))
            else:
                st = f" ({m['status']})" if m.get("status") and m["status"] != "loaded" else ""
                mtxt.append(S(name + st, "dim"))
        if len(models) > 4:
            mtxt.append(S(f"+{len(models) - 4} more", "bright_black"))
        bits.append(S("models ", "dim") + " · ".join(mtxt))
    swap = snap.get("swap")
    if swap:
        s = S("swap ", "dim") + S(f"{swap.get('from') or '?'} → {swap.get('to') or '?'}", "yellow")
        if swap.get("phase"):
            s += S(f" {swap['phase']}", "bright_black")
        if swap.get("waiting"):
            s += S(f" · {int(swap['waiting'])} waiting", "bright_black")
        bits.append(s)
    replicas = snap.get("replicas") or []
    if replicas:
        rtxt = " · ".join(S(f"gpu{r.get('gpu')} {r.get('state') or '—'}", "bright_black")
                          for r in replicas[:4])
        bits.append(S("replicas ", "dim") + rtxt)
    line = "  ".join(bits)
    return clip(line, width)


def render_header(snap: dict, width: int) -> list[str]:
    live, engine = snap["live"], snap["engine"]
    state = live.get("state") or "idle"
    model = engine.get("model") or "—"
    lines = []
    title = S("BASALT", "bold", "bright_magenta") + S("  resource monitor", "dim")
    lines.append(padr(title, width // 2) + padl(S(f"{snap['url']}", "bright_black"), width // 2))
    state_txt = S(state.upper(), "bold", state_color(state))
    if state == "loading" and live.get("load_percent") is not None:
        state_txt = S(f"LOADING {live['load_percent']:.0f}%", "bold", "yellow")
    ctx = ""
    if engine.get("max_context"):
        ctx = S(f"  ctx {fmt_int(engine['max_context'])}", "dim")
    drv = snap.get("static", {})
    drv_bits = [b for b in [drv.get("driver"), ("cuda " + drv["cuda"]) if drv.get("cuda") else None] if b]
    drv_txt = S("  " + "   ".join(drv_bits), "bright_black") if drv_bits else ""
    mid = f"{S('model ', 'dim')}{S(model, 'bold')}{ctx}{drv_txt}"
    lines.append(padr(mid, width - vis(state_txt) - 2) + "  " + state_txt)
    scope = _scope_bits(snap, width)
    if scope:
        lines.append(padr("  " + scope, width))
    lines.append(_hr(width))
    return lines


def render_throughput(snap: dict, width: int) -> list[str]:
    live, best = snap["live"], snap["best"]
    hist = snap["history"]
    tok_s = live.get("tok_s")
    prefill = live.get("prefill_tok_s")
    lines = [_hr(width, "THROUGHPUT")]
    tok_txt = S(f"{tok_s:6.1f}", "bold", "bright_green") if tok_s is not None else S("   —   ", "bright_black")
    pre_txt = S(f"{prefill:8.1f}", "bright_cyan") if prefill is not None else S("   —    ", "bright_black")
    row1 = (f"{S('decode ', 'dim')}{tok_txt} {S('tok/s', 'dim')}    "
            f"{S('prefill ', 'dim')}{pre_txt} {S('tok/s', 'dim')}")
    spark_tok = spark(hist.get("tok_s"), width=min(40, width))
    if spark_tok:
        row1 += "   " + S("60s ", "bright_black") + S(spark_tok, "bright_green")
    lines.append(padr(row1, width))
    best_bits = []
    if best.get("decode_tok_s"):
        best_bits.append(S(f"best decode {best['decode_tok_s']:.0f} tok/s", "bright_black"))
    if best.get("prefill_tok_s"):
        best_bits.append(S(f"best prefill {best['prefill_tok_s']:.0f} tok/s", "bright_black"))
    if best_bits:
        lines.append(padr("   ".join(best_bits), width))
    return lines


def render_gpus(snap: dict, width: int) -> list[str]:
    gpus = snap["gpus"]
    hist_by_index = {h.get("index"): h for h in snap["history"].get("gpus", [])}
    lines = [_hr(width, f"GPU ({len(gpus)})" if gpus else "GPU")]
    if not gpus:
        lines.append(padr(S("no GPU readings from the server", "bright_black"), width))
        return lines
    for g in gpus:
        name = g.get("name") or f"GPU {g.get('index')}"
        head = f"{S(name, 'bold', 'bright_white')}"
        if g.get("throttle"):
            head += S(f"  ⚠ {g['throttle']}", "yellow")
        lines.append(padr(head, width))
        # VRAM bar
        vfrac = pct(g.get("mem_used"), g.get("mem_total"))
        vram_line = (f"  {S('VRAM ', 'dim')}"
                     f"{S(fmt_bytes(g.get('mem_used')), 'bold'):>9}"
                     f"{S(' / ' + fmt_bytes(g.get('mem_total')), 'dim')}"
                     f"  {S(bar(vfrac, 24), 'bright_blue' if (vfrac or 0) < 85 else 'bright_red')}"
                     f" {S(f'{vfrac:4.1f}%' if vfrac is not None else '   —  ', 'dim')}")
        lines.append(padr(vram_line, width))
        # vram parts
        vp = g.get("vram_parts") or {}
        if any(vp.get(k) for k in ("experts", "kv", "other")):
            parts = "  " + S("split ", "bright_black")
            parts += S("experts ", "dim") + S(fmt_bytes(vp.get("experts")), "bright_magenta")
            parts += S("  kv ", "dim") + S(fmt_bytes(vp.get("kv")), "bright_cyan")
            parts += S("  other ", "dim") + S(fmt_bytes(vp.get("other")), "bright_black")
            lines.append(padr(parts, width))
        # util / temp / power row with sparklines
        hg = hist_by_index.get(g.get("index"), {})
        util_spark = spark(hg.get("util"), width=20)
        temp_spark = spark(hg.get("temp"), width=20)
        power_spark = spark(hg.get("power"), width=20)
        util = g.get("util")
        ucol = "bright_green" if (util or 0) < 70 else ("yellow" if (util or 0) < 90 else "bright_red")
        row = (f"  {S('util ', 'dim')}{S(f'{util:5.1f}%' if util is not None else '   —  ', ucol)}"
               f" {S(util_spark, ucol)}")
        lines.append(padr(row, width))
        temp = g.get("temp")
        tcol = "bright_green" if (temp is not None and temp < 70) else ("yellow" if (temp is not None and temp < 85) else "bright_red")
        powv = g.get("power")
        plim = g.get("power_limit")
        pow_txt = f"{powv:6.1f}W" if powv is not None else "   —  "
        if plim:
            pow_txt += f"/{plim:.0f}W"
        row = (f"  {S('temp ', 'dim')}{S(f'{temp:5.1f}°C' if temp is not None else '   —  ', tcol)}"
               f" {S(temp_spark, tcol)}   {S('power ', 'dim')}{S(pow_txt, 'bright_yellow')} {S(power_spark, 'bright_yellow')}")
        lines.append(padr(row, width))
        # clocks / pcie / expert slots
        bits = []
        if g.get("sm_clock"):
            bits.append(S(f"sm {g['sm_clock']:.0f}MHz", "bright_black"))
        if g.get("mem_clock"):
            bits.append(S(f"mem {g['mem_clock']:.0f}MHz", "bright_black"))
        if g.get("pcie_gen") or g.get("pcie_gen_max"):
            w = f"x{int(g['pcie_width'])}" if g.get("pcie_width") else ""
            bits.append(S(f"pcie gen{int(g['pcie_gen'] or g['pcie_gen_max'])}{(' ' + w) if w else ''}", "bright_black"))
        if g.get("pcie_rx_mb") is not None:
            bits.append(S(f"rx {g['pcie_rx_mb']:.0f}MB/s", "bright_black"))
        if g.get("expert_slots") is not None:
            bits.append(S(f"expert slots {fmt_int(g['expert_slots'])}", "bright_magenta"))
        if g.get("h2d_gbps") is not None:
            bits.append(S(f"h2d {g['h2d_gbps']:.1f}GB/s", "bright_black"))
        if bits:
            lines.append(padr("  " + S("  ".join(bits), "bright_black"), width))
    return lines


def render_memory(snap: dict, width: int) -> list[str]:
    ram, cpu, disk = snap["ram"], snap["cpu"], snap["disk"]
    lines = [_hr(width, "MEMORY / CPU")]
    rfrac = pct(ram.get("used"), ram.get("total"))
    row = (f"  {S('RAM  ', 'dim')}{S(fmt_bytes(ram.get('used')), 'bold'):>9}{S(' / ' + fmt_bytes(ram.get('total')), 'dim')}"
           f"  {S(bar(rfrac, 24), 'bright_blue' if (rfrac or 0) < 85 else 'bright_red')}"
           f" {S(f'{rfrac:4.1f}%' if rfrac is not None else '   —  ', 'dim')}")
    lines.append(padr(row, width))
    rp = ram.get("parts") or {}
    if any(rp.get(k) for k in ("experts", "page_cache", "other")):
        parts = "  " + S("split ", "bright_black")
        parts += S("experts ", "dim") + S(fmt_bytes(rp.get("experts")), "bright_magenta")
        parts += S("  page cache ", "dim") + S(fmt_bytes(rp.get("page_cache")), "bright_cyan")
        parts += S("  other ", "dim") + S(fmt_bytes(rp.get("other")), "bright_black")
        lines.append(padr(parts, width))
    cpu_load = cpu.get("load")
    ccol = "bright_green" if (cpu_load or 0) < 70 else ("yellow" if (cpu_load or 0) < 90 else "bright_red")
    crow = f"  {S('CPU  ', 'dim')}{S(f'{cpu_load:5.1f}%' if cpu_load is not None else '   —  ', ccol)}"
    cores = []
    if cpu.get("cores"):
        cores.append(f"{int(cpu['cores'])}C")
    if cpu.get("threads"):
        cores.append(f"{int(cpu['threads'])}T")
    if cpu.get("name"):
        crow += S("  " + clip(cpu["name"], 40), "bright_black")
    elif cores:
        crow += S("  " + "/".join(cores), "bright_black")
    lines.append(padr(crow, width))
    if disk.get("read_mb") is not None:
        dval = disk["read_mb"]
        lines.append(padr(f"  {S('disk ', 'dim')}{S(f'{dval:.1f}', 'bright_black')} MB/s read", width))
    return lines


def render_serving(snap: dict, width: int) -> list[str]:
    live, totals = snap["live"], snap["totals"]
    lines = [_hr(width, "SERVING")]
    active = live.get("slots_active")
    total = live.get("slots_total")
    queued = live.get("queue_depth")
    if live.get("queued") is not None and queued is None:
        queued = live.get("queued")
    row = f"  {S('slots ', 'dim')}{S(f'{int(active)}/{int(total)}' if (active is not None and total) else (str(int(active)) if active is not None else '—'), 'bold')}"
    row += S("  running ", "dim") + S(fmt_int(live.get("slots_active")) if active is not None else "—", "bright_green")
    row += S("  queued ", "dim") + S(fmt_int(queued) if queued is not None else "0", "yellow" if (queued or 0) > 0 else "dim")
    lines.append(padr(row, width))
    trow = (f"  {S('tokens ', 'dim')}prompt {S(fmt_int(totals.get('prompt_tokens')), 'bright_cyan')}"
            f"  gen {S(fmt_int(totals.get('gen_tokens')), 'bright_green')}"
            f"  cache-hit {S(fmt_int(totals.get('reused_tokens')), 'bright_black')}")
    if totals.get("requests") is not None:
        trow += S(f"  reqs {fmt_int(totals['requests'])}", "bright_black")
    lines.append(padr(trow, width))
    return lines


def render_requests(snap: dict, width: int) -> list[str]:
    reqs = snap["requests"]
    lines = [_hr(width, "RECENT REQUESTS")]
    if not reqs:
        lines.append(padr(S("none yet", "bright_black"), width))
        return lines
    # column header
    hdr = (padr(S("when", "bright_black"), 10) + padr(S("state", "bright_black"), 10)
           + padr(S("prompt", "bright_black"), 9) + padr(S("out", "bright_black"), 8)
           + padr(S("tok/s", "bright_black"), 8) + padr(S("dur", "bright_black"), 8) + "path")
    lines.append(padr(hdr, width))
    for r in reqs:
        t = r.get("time")
        when = time.strftime("%H:%M:%S", time.localtime(t)) if t else "—"
        st = r.get("state") or "—"
        scol = {"done": "green", "error": "bright_red"}.get(st, "yellow")
        cells = (padr(when, 10) + padr(S(st, scol), 10)
                 + padr(fmt_int(r.get("prompt_tokens")), 9) + padr(fmt_int(r.get("output_tokens")), 8)
                 + padr(fmt_num(r.get("tok_s"), 1), 8) + padr(fmt_num(r.get("duration_s"), 1) + "s", 8)
                 + clip(str(r.get("path") or ""), max(0, width - 55)))
        lines.append(padr(cells, width))
    return lines


def render_engine(snap: dict, width: int) -> list[str]:
    engine = snap["engine"]
    lines = [_hr(width, "ENGINE")]
    bits = []
    if engine.get("model"):
        bits.append(S("model ", "dim") + S(engine["model"], "bold"))
    if engine.get("max_context"):
        bits.append(S("max_ctx ", "dim") + S(fmt_int(engine["max_context"]), "bright_cyan"))
    if engine.get("expert_total") is not None:
        e = S("experts ", "dim") + S(fmt_int(engine.get("expert_slots")) if engine.get("expert_slots") is not None else "—", "bright_magenta")
        e += S("/" + fmt_int(engine["expert_total"]), "bright_black")
        bits.append(e)
    if engine.get("spill_experts"):
        s = S("spill ", "dim") + S(fmt_int(engine["spill_experts"]), "yellow")
        if engine.get("spill_bytes"):
            s += S(" (" + fmt_bytes(engine["spill_bytes"]) + ")", "bright_black")
        bits.append(s)
    if engine.get("error"):
        bits.append(S("error: " + str(engine["error"]), "bright_red"))
    if bits:
        lines.append(padr("  " + S("   ".join(bits), ""), width))
    conv = snap.get("conversation") or {}
    if conv.get("parked") is not None or conv.get("bytes"):
        c = S("conversation cache ", "dim") + S(fmt_int(conv.get("parked")) if conv.get("parked") is not None else "—", "bright_black")
        c += S(" parked, " + fmt_bytes(conv.get("bytes")) if conv.get("bytes") else "", "bright_black")
        lines.append(padr("  " + c, width))
    return lines


def render(snap: dict, width: int, note: str | None = None) -> str:
    blocks = []
    blocks += render_header(snap, width)
    blocks += render_throughput(snap, width)
    blocks += render_gpus(snap, width)
    blocks += render_memory(snap, width)
    blocks += render_serving(snap, width)
    blocks += render_tasks(snap, width)
    blocks += render_engine(snap, width)
    if snap["format"] == "json" or snap["requests"]:
        blocks += render_requests(snap, width)
    blocks.append("")
    src = f"source: {snap['format']}" + (f" · {note}" if note else "")
    blocks.append(S(f"updated {time.strftime('%H:%M:%S')}  ·  {src}  ·  Ctrl-C to quit", "bright_black"))
    return "\n".join(blocks)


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


def watch(args, base: str, width: int, hist) -> None:
    """Watch mode. Follows Basalt's pushed state stream — the feed the web dashboard reads — which
    carries the per-slot task rows, and falls back to polling /metrics when the stream is
    unavailable (older server, proxy, wrong key). Draws in place; raises KeyboardInterrupt to quit."""
    interval = max(0.05, args.interval)
    first = [True]

    def draw(frame: str) -> None:
        if sys.stdout.isatty():
            sys.stdout.write("\x1b[2J\x1b[H" if first[0] else "\x1b[H")
            sys.stdout.write(frame)
            sys.stdout.write("\x1b[J")          # erase any leftover lines from a taller previous frame
        else:
            sys.stdout.write(frame)
        sys.stdout.flush()
        first[0] = False

    def draw_error(err: str, note: str) -> None:
        draw(_hr(width, "BASALT RESOURCE MONITOR") + "\n"
             + S(f"  ⚠ {err}", "bright_red") + "\n"
             + S(f"  {note}", "bright_black"))

    def poll(note: str | None) -> None:
        while True:
            try:
                snap = make_snapshot(base, args.api_key, args.model, args.timeout, args.prometheus, hist)
            except MonitorError as e:
                draw_error(str(e), f"retrying every {interval:g}s · Ctrl-C to quit")
                time.sleep(interval)
                continue
            draw(render(snap, width, note=note))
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
                    draw(render(snap, width))
                    last_draw = now
            raise MonitorError("state stream closed by the server")
        except KeyboardInterrupt:
            raise
        except MonitorError as e:
            fails += 1
            if fails >= 3:
                draw_error(str(e), f"falling back to /metrics polling every {interval:g}s · Ctrl-C to quit")
                break
            draw_error(str(e), f"state stream: retrying in {interval:g}s · Ctrl-C to quit")
            time.sleep(interval)
    poll("stream unavailable · polling /metrics")


def main(argv=None) -> int:
    global S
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
    ap.add_argument("--width", type=int, default=0, help="render width (default: terminal width, capped at 100)")
    ap.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout seconds (default 5)")
    args = ap.parse_args(argv)

    _enable_windows_ansi()
    _stdout_utf8()
    forced = True if args.color else (False if args.no_color else None)
    S = Style(_color_enabled(forced))

    import shutil
    term_w = shutil.get_terminal_size((100, 30)).columns
    width = args.width if args.width > 0 else max(60, min(term_w, 100))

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
        watch(args, base, width, hist)
    except KeyboardInterrupt:
        if sys.stdout.isatty():
            sys.stdout.write("\x1b[0m\n")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())