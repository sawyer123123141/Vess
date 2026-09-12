"""Local browser preview for Vess' native 64x64 frame."""

from __future__ import annotations

import threading

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from output.display import DisplayTarget
from state import State

_INDEX = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Vess</title>
  <style>
    :root { color-scheme: dark; }
    * { box-sizing: border-box; }
    body { background: #0d1118; color: #e5edf7; font: 16px system-ui, sans-serif;
           margin: 0; padding: 32px 16px; }
    main { max-width: 576px; margin: auto; }
    header { display: flex; align-items: baseline; justify-content: space-between; }
    h1 { margin: 0; font-size: 24px; letter-spacing: -.04em; font-weight: 600; }
    #connection { color: #aebed0; font-size: 13px; }
    .stage { margin-top: 24px; padding: 16px; background: #000; border: 1px solid #263344;
             border-radius: 24px; overflow: hidden; }
    img { display: block; background: #000; image-rendering: pixelated;
          width: 100%; aspect-ratio: 1; transition: opacity .2s; }
    img.stale { opacity: .35; }
    .activity { min-height: 90px; padding: 20px 4px; }
    #activity { margin: 0; font-size: 19px; font-weight: 500; }
    #hint { margin: 6px 0 0; color: #aebed0; font-size: 14px; }
    .controls { display: flex; align-items: center; justify-content: space-between;
                gap: 12px; flex-wrap: wrap; border-top: 1px solid #263344; padding-top: 20px; }
    label { display: flex; align-items: center; gap: 12px; font-size: 14px; }
    button, input { font: inherit; min-height: 44px; }
    input[type=color] { width: 48px; background: #17202d; border: 1px solid #3b4e66;
                        border-radius: 8px; cursor: pointer; padding: 4px; }
    button { border: 1px solid #3b4e66; background: #17202d; color: #e5edf7;
             border-radius: 10px; padding: 8px 14px; cursor: pointer; }
    button:hover { background: #233249; }
    :focus-visible { outline: 2px solid #8dcaff; outline-offset: 4px; }
    button:disabled, input:disabled { opacity: .5; cursor: wait; }
    #control-feedback { min-height: 20px; color: #aebed0; font-size: 13px; }
    details { margin-top: 24px; border-top: 1px solid #263344; padding-top: 16px; }
    summary { color: #aebed0; cursor: pointer; font-size: 13px; }
    #debug { font: 12px/1.6 ui-monospace, monospace; color: #aebed0;
             padding: 12px; background: #121a25; border-radius: 10px;
             white-space: pre-wrap; overflow-wrap: anywhere; }
    @media (prefers-reduced-motion: reduce) { img { transition: none; } }
  </style>
</head>
<body>
  <main>
  <header><h1>Vess</h1><span id="connection" role="status">Connecting…</span></header>
  <div class="stage"><img id="preview" class="stale" alt="Live Vess face preview"></div>
  <section class="activity" aria-live="polite" aria-atomic="true">
    <h2 id="activity">Connecting</h2><p id="hint">Waiting for Vess.</p>
  </section>
  <section class="controls" aria-label="Appearance">
    <label>Eye colour <input id="color" type="color" value="#64b4ff"></label>
    <button id="reset" type="button">Use mood colour</button>
  </section>
  <p id="control-feedback" role="status"></p>
  <details>
    <summary>Diagnostics</summary>
    <pre id="debug">Connecting…</pre>
  </details>
  </main>
  <script>
    const preview = document.querySelector('#preview');
    const color = document.querySelector('#color');
    const debug = document.querySelector('#debug');
    const connection = document.querySelector('#connection');
    const activity = document.querySelector('#activity');
    const hint = document.querySelector('#hint');
    const reset = document.querySelector('#reset');
    const feedback = document.querySelector('#control-feedback');
    let previewUrl = '';
    let frameReady = false;
    let runtime = null;

    function updateActivity() {
      preview.classList.toggle('stale', !frameReady);
      const connectionLabel = frameReady && runtime ? 'Connected locally' : 'Reconnecting…';
      if (connection.textContent !== connectionLabel) connection.textContent = connectionLabel;
      const mode = !frameReady ? 'offline' : !runtime ? 'unknown'
          : !runtime.ready ? 'starting'
          : runtime.listening ? 'listening' : runtime.thinking ? 'thinking'
          : runtime.speaking ? 'speaking' : 'idle';
      const labels = {
        offline: ['Preview unavailable', 'Trying to reconnect to Vess.'],
        unknown: ['Status unavailable', 'The face is connected. Retrying voice status.'],
        starting: ['Starting', 'Loading the local voice.'],
        listening: ['Listening', 'Go ahead.'],
        thinking: ['Thinking', 'Putting a response together.'],
        speaking: ['Speaking', 'You can interrupt me.'],
        idle: ['Idle', 'No conversation in progress.'],
      };
      const [title, detail] = labels[mode];
      // Avoid repeatedly announcing unchanged labels to screen readers.
      if (activity.textContent !== title) activity.textContent = title;
      if (hint.textContent !== detail) hint.textContent = detail;
    }

    async function request(path, options = {}) {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 4000);
      try {
        const response = await fetch(path, { ...options, cache: 'no-store', signal: controller.signal });
        if (!response.ok) throw new Error(`Request failed: ${response.status}`);
        // Consume the body inside the deadline, including stalled transfers.
        return await response.blob();
      } finally {
        clearTimeout(timeout);
      }
    }

    async function poll() {
      let delay = 1000 / 30;
      try {
        if (document.hidden) { delay = 1000; return; }
        const nextUrl = URL.createObjectURL(await request(`/frame.png?${Date.now()}`));
        try {
          const decoded = new Image();
          decoded.src = nextUrl;
          await decoded.decode();
          const oldUrl = previewUrl;
          previewUrl = nextUrl;
          preview.src = nextUrl;
          if (oldUrl) URL.revokeObjectURL(oldUrl);
          frameReady = true;
        } catch (error) {
          URL.revokeObjectURL(nextUrl);
          throw error;
        }
      } catch {
        frameReady = false;
        delay = 1000;
      } finally {
        updateActivity();
        setTimeout(poll, delay);
      }
    }

    async function pollDebug() {
      try {
        if (document.hidden) return;
        const snapshot = JSON.parse(await (await request('/debug')).text());
        if (!snapshot.runtime || ['ready', 'listening', 'thinking', 'speaking'].some(
            name => typeof snapshot.runtime[name] !== 'boolean')) throw new Error('Invalid status');
        debug.textContent = formatDebug(snapshot);
        runtime = snapshot.runtime;
      } catch {
        runtime = null;
        debug.textContent = 'Status unavailable. Retrying…';
      } finally {
        updateActivity();
        setTimeout(pollDebug, 500);
      }
    }

    function formatDebug(snapshot) {
      const runtime = Object.entries(snapshot.runtime)
          .map(([name, value]) => `${name}: ${value}`).join('  ');
      const values = Object.entries(snapshot.values)
          .map(([name, value]) => `${name}: ${value}`).join('\\n');
      const events = snapshot.events.slice(-8).reverse().map(event => {
        const { timestamp, event: name, ...details } = event;
        return `${new Date(timestamp * 1000).toLocaleTimeString()}  ${name} ${JSON.stringify(details)}`;
      }).join('\\n');
      return [runtime, values, events].filter(Boolean).join('\\n\\n');
    }

    async function saveColor(options, message) {
      color.disabled = reset.disabled = true;
      feedback.textContent = 'Applying…';
      try {
        await request('/color', options);
        feedback.textContent = message;
      } catch {
        feedback.textContent = 'Could not apply colour. Please try again.';
      } finally {
        color.disabled = reset.disabled = false;
      }
    }
    color.addEventListener('change', () => {
      const hex = color.value.slice(1);
      const channels = [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16));
      saveColor({ method: 'PUT', headers: { 'content-type': 'application/json' },
                  body: JSON.stringify({ color: channels }) }, 'Eye colour applied.');
    });
    reset.addEventListener('click', () => {
      saveColor({ method: 'DELETE' }, 'Following mood colour.');
    });
    poll();
    pollDebug();
  </script>
</body>
</html>
"""


class ColorRequest(BaseModel):
    color: list[int]


class WebPreview(DisplayTarget):
    """Keeps the latest frame available without slowing the render loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None

    def show(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame.copy()

    def png(self) -> bytes | None:
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
        if frame is None:
            return None
        ok, encoded = cv2.imencode(
            ".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("cannot encode preview frame")
        return encoded.tobytes()


class WebServer:
    """Runs the local control UI without owning the render loop."""

    def __init__(
        self,
        state: State,
        port: int,
        event_log: object | None = None,
        command_registry: object | None = None,
    ) -> None:
        self.preview = WebPreview()
        self.command_registry = command_registry
        config = uvicorn.Config(
            create_app(
                state,
                self.preview,
                event_log,
                command_registry=command_registry,
            ),
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
            ws="none",
        )
        self._server = uvicorn.Server(config)
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._server.run, name="web", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def create_app(
    state: State,
    preview: WebPreview,
    event_log: object | None = None,
    *,
    command_registry: object | None = None,
) -> FastAPI:
    """Build the local web app around the supplied state and frame target."""
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX

    @app.get("/frame.png")
    def frame() -> Response:
        encoded = preview.png()
        if encoded is None:
            raise HTTPException(status_code=503, detail="preview not ready")
        return Response(encoded, media_type="image/png")

    @app.get("/debug")
    def debug() -> dict[str, object]:
        return state.debug_snapshot()

    @app.get("/commands")
    def commands() -> dict[str, object]:
        if command_registry is None:
            raise HTTPException(status_code=503, detail="command registry unavailable")
        return command_registry.catalog()

    @app.post("/commands")
    def execute_command(payload: dict[str, object]) -> dict[str, object]:
        if command_registry is None:
            raise HTTPException(status_code=503, detail="command registry unavailable")
        call = command_registry.validate(payload)
        if call is None:
            raise HTTPException(status_code=422, detail="command is not allowed")
        try:
            result = command_registry.execute(call)
        except Exception as error:
            raise HTTPException(status_code=500, detail="command execution failed") from error
        if event_log is not None:
            event_log.append("command_executed", result.event_payload)
        state.record_debug(
            "command_executed",
            source="web",
            **result.event_payload,
        )
        return {
            "spoken_response": result.spoken_response,
            "command": result.event_payload,
        }

    @app.put("/color")
    def set_color(request: ColorRequest) -> dict[str, list[int]]:
        color = request.color
        if len(color) != 3 or any(channel < 0 or channel > 255 for channel in color):
            raise HTTPException(status_code=422, detail="color must be three values from 0 to 255")
        with state.locked():
            state.color = tuple(color)
        if event_log is not None:
            event_log.append("color_override_set", {"color": color})
        return {"color": color}

    @app.delete("/color")
    def reset_color() -> dict[str, None]:
        with state.locked():
            state.color = None
        if event_log is not None:
            event_log.append("color_override_cleared", {})
        return {"color": None}

    return app
