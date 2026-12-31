"""Balanced Nation — Lightweight HTTP server & JSON API (Python stdlib + NumPy)."""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))

import sim as S  # noqa: E402
import llm_hook  # noqa: E402

PORT = int(os.environ.get("PORT", "8093"))
STATIC = APP / "static"
MAX_BODY = 65536
START_TIME = time.time()

_LOCK = threading.Lock()
GAME = S.BalancedNationSim(npc_per_nation=40, seed=42, wars_enabled=True, preset="three_models")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        # Quiet normal polling logs; keep errors visible
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes | str, ctype: str = "application/json; charset=utf-8") -> None:
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if path == "/health":
            with _LOCK:
                tick = GAME.tick
                n_agents = GAME.n_agents
            self._send(200, json.dumps({
                "ok": True,
                "app": "balanced-nation",
                "version": "0.4.0",
                "tick": tick,
                "n_agents": n_agents,
                "llm_hook": llm_hook.llm_enabled(),
                "uptime_s": round(time.time() - START_TIME, 1),
            }))
            return

        if path == "/api/scenarios":
            sp = Path(__file__).parent / "scenarios_v04.json"
            self._send(200, sp.read_text() if sp.exists() else json.dumps({"scenarios": []}))
            return

        if path == "/api/state":
            vn = None
            if "view_nation" in qs:
                try:
                    vn = int(qs["view_nation"][0])
                except ValueError:
                    vn = None
            with _LOCK:
                state = GAME.get_state(view_nation=vn)
            self._send(200, json.dumps(state))
            return

        if path == "/api/presets":
            self._send(200, json.dumps({"presets": S.DEFAULT_PRESETS}))
            return

        if path in ("/", "/index.html"):
            fp = STATIC / "index.html"
            if fp.exists():
                self._send(200, fp.read_bytes(), "text/html; charset=utf-8")
                return
            self._send(404, "index.html missing", "text/plain")
            return

        self._send(404, json.dumps({"error": "Not found"}))

    def do_POST(self) -> None:
        global GAME
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_json()

        if path == "/api/new":
            preset = str(body.get("preset", "three_models"))
            nations = body.get("nations")
            npc_per_nation = max(10, min(1000, int(body.get("npc_per_nation", 40))))
            seed = int(body.get("seed", 42))
            wars_enabled = bool(body.get("wars_enabled", True))
            interaction = str(body.get("interaction", "open"))
            player_nation = int(body.get("player_nation", 0))
            try:
                new_sim = S.BalancedNationSim(
                    nations=nations,
                    npc_per_nation=npc_per_nation,
                    seed=seed,
                    wars_enabled=wars_enabled,
                    player_nation=player_nation,
                    preset=preset,
                    interaction=interaction,
                )
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}))
                return
            with _LOCK:
                GAME = new_sim
                state = GAME.get_state()
            self._send(200, json.dumps(state))
            return

        if path == "/api/step":
            n_ticks = max(1, min(1200, int(body.get("ticks", 1))))
            vn = body.get("view_nation")
            with _LOCK:
                GAME.step(n_ticks)
                state = GAME.get_state(view_nation=int(vn) if vn is not None else None)
            self._send(200, json.dumps(state))
            return

        if path == "/api/action":
            action = str(body.get("action", ""))
            params = body.get("params") or {}
            vn = body.get("view_nation")
            with _LOCK:
                res = GAME.player_action(action, params)
                # Non-walk actions advance 1 month so the world responds immediately!
                if res.get("ok") and action != "walk":
                    GAME.step(1)
                state = GAME.get_state(view_nation=int(vn) if vn is not None else None)
            self._send(200, json.dumps({"result": res, "state": state}))
            return

        if path == "/api/experiment":
            seeds = body.get("seeds", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            if not isinstance(seeds, list) or not seeds:
                seeds = [1, 2, 3, 4, 5]
            seeds = [int(s) for s in seeds[:12]]
            npc_per_nation = max(10, min(250, int(body.get("npc_per_nation", 40))))
            wars_enabled = bool(body.get("wars_enabled", True))
            preset = str(body.get("preset", "three_models"))
            res = S.run_multi_seed_experiment(
                seeds=seeds,
                npc_per_nation=npc_per_nation,
                wars_enabled=wars_enabled,
                preset=preset,
            )
            self._send(200, json.dumps(res))
            return

        self._send(404, json.dumps({"error": "Not found"}))


def run_server(port: int = PORT) -> None:
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)

    def _stop(*_args) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"Balanced Nation listening on http://0.0.0.0:{port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    run_server()
