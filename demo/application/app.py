"""ToneAI demo application server.

Serves the frontend and streams real-time emotion predictions to the
browser over WebSocket.

Architecture:
    Audio thread  →  asyncio.Queue  →  WebSocket broadcaster  →  Browser
    (sounddevice)                       (FastAPI async task)

Usage:
    from demo.application import run
    from demo.model import MockEmotionModel

    run(model=MockEmotionModel())          # uses mock model
    run(model=MyTrainedModel(), port=8000) # uses real model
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
from ..input.audio_processor import AudioProcessor
from ..model.base import EmotionModel, EMOTION_LABELS, Prediction
from ..model.predictor import Predictor

STATIC_DIR = pathlib.Path(__file__).parent / "static"


class _DemoServer:
    """Internal server state — manages clients and the prediction queue."""

    def __init__(self):
        self.clients: list[WebSocket] = []
        self.queue: asyncio.Queue[Prediction] = asyncio.Queue()

    # ------------------------------------------------------------------
    # WebSocket client management
    # ------------------------------------------------------------------

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket):
        self.clients.remove(ws)

    async def broadcast(self, prediction: Prediction):
        payload = json.dumps({
            "label":      prediction.label,
            "confidence": round(prediction.confidence * 100),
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

    # ------------------------------------------------------------------
    # Async broadcast loop (runs as a FastAPI background task)
    # ------------------------------------------------------------------

    async def broadcast_loop(self):
        while True:
            prediction = await self.queue.get()
            await self.broadcast(prediction)

    # ------------------------------------------------------------------
    # Audio pipeline (runs in a daemon thread)
    # ------------------------------------------------------------------

    def start_audio_thread(self, predictor: Predictor, loop: asyncio.AbstractEventLoop):
        def _run():
            with AudioCapture() as capture:
                for chunk in capture:
                    prediction = predictor.run(chunk)
                    asyncio.run_coroutine_threadsafe(
                        self.queue.put(prediction), loop
                    )

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()


def create_app(model: EmotionModel) -> FastAPI:
    """Build and return the FastAPI application.

    Args:
        model: Any EmotionModel subclass. Swap this out when the real
               trained model is ready.
    """
    server = _DemoServer()
    predictor = Predictor(model=model, processor=AudioProcessor())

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
                await ws.receive_text()   # keep-alive ping from client
        except WebSocketDisconnect:
            server.disconnect(ws)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


def run(model: EmotionModel, host: str = "127.0.0.1", port: int = 8000):
    """Start the ToneAI demo server.

    Args:
        model: EmotionModel instance to use for inference.
        host:  Bind address. Default: localhost only.
        port:  HTTP port. Default: 8000.
    """
    app = create_app(model)
    uvicorn.run(app, host=host, port=port)
