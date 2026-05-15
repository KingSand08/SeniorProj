"""ToneAI demo application server.

Serves the frontend and streams real-time emotion + intensity predictions
to the browser over WebSocket.

Architecture:
    Audio thread  →  asyncio.Queue  →  WebSocket broadcaster  →  Browser
    (sounddevice)                       (FastAPI async task)

Usage:
    from demo.application import run
    from demo.model.predictor import Predictor
    run(predictor=predictor)
"""

import asyncio
import json
import threading
import pathlib
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn

from ..input.audio_capture import AudioCapture
from ..model.base import EMOTION_LABELS, Prediction
from ..model.predictor import Predictor

STATIC_DIR = pathlib.Path(__file__).parent / "static"


class _DemoServer:
    """Internal server state — manages clients and the prediction queue."""

    def __init__(self):
        self.clients: list[WebSocket] = []
        self.queue: asyncio.Queue[Prediction] = asyncio.Queue()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket):
        self.clients.remove(ws)

    async def broadcast(self, prediction: Prediction):
        payload = json.dumps({
            "label":                prediction.label,
            "confidence":           round(prediction.confidence * 100),
            "intensity":            prediction.intensity,
            "intensity_confidence": round(prediction.intensity_confidence * 100),
            "petal_emotion":        prediction.petal_emotion,
            "scores": {
                label: round(score * 100)
                for label, score in zip(EMOTION_LABELS, prediction.scores)
            },
        })
        dead = []
        for client in self.clients:
            try:
                await client.send_text(payload)
            except Exception:
                dead.append(client)
        for client in dead:
            self.clients.remove(client)

    async def broadcast_loop(self):
        while True:
            prediction = await self.queue.get()
            await self.broadcast(prediction)

    def start_audio_thread(self, predictor: Predictor, loop: asyncio.AbstractEventLoop):
        def _run():
            with AudioCapture() as capture:
                for chunk in capture:
                    prediction = predictor.run(chunk)
                    asyncio.run_coroutine_threadsafe(self.queue.put(prediction), loop)

        threading.Thread(target=_run, daemon=True).start()


def create_app(predictor: Predictor) -> FastAPI:
    """Build and return the FastAPI application."""
    server = _DemoServer()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_event_loop()
        server.start_audio_thread(predictor, loop)
        task = asyncio.create_task(server.broadcast_loop())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC_DIR / "index.html").read_text()

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await server.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            server.disconnect(ws)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def run(predictor: Predictor, host: str = "127.0.0.1", port: int = 8000):
    """Start the ToneAI demo server."""
    app = create_app(predictor)
    uvicorn.run(app, host=host, port=port)
