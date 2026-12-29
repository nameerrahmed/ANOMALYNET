from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from . import traffic_generator
from .attack_guide import attack_guide
from .pcap_reader import MAX_PACKETS, CaptureError
from .features import LEVELS
from .live_monitor import Monitor
from .ml_models import pretrained_bert
from .ml_models.model_list import MODELS
from .paths import DIST
from .workbench import ATTACKS, DEMOS, NotFound, Workbench

MAX_UPLOAD = 100 * 1024 * 1024

bench = Workbench()
monitor = Monitor(bench)
LOCAL = {"127.0.0.1", "localhost", "testserver"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Generating and reading the training traffic is slow the first time: start right away.
    def warm_up():
        monitor.resume()
        train(TrainRequest())

    threading.Thread(target=warm_up, daemon=True).start()
    yield
    monitor.shutdown()


app = FastAPI(title="AnomalyNet", lifespan=lifespan)
# Uploaded captures are private: answer only to this computer's own names.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=sorted(LOCAL))


@app.middleware("http")
async def _own_pages_only(request: Request, call_next):
    """Another website open in the same browser must not be able to stop the monitor."""
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).hostname not in LOCAL:
        return JSONResponse({"detail": "Requests from other websites are refused."}, 403)
    return await call_next(request)


@app.exception_handler(NotFound)
def _not_found(_: Request, e: NotFound):
    return JSONResponse({"detail": str(e.args[0])}, 404)


@app.exception_handler(CaptureError)
@app.exception_handler(ValueError)
def _bad_input(_: Request, e: ValueError):
    return JSONResponse({"detail": str(e)}, 400)


class TrainRequest(BaseModel):
    level: Literal["packet", "window"] = "window"
    mode: Literal["time", "count"] = "time"
    size: float = Field(2, ge=0.5, le=1000)
    features: list[str] = []
    models: list[str] = list(MODELS)
    holdout: str | None = None
    fpr: float = Field(0.01, ge=0.001, le=0.1)
    baseline: str | None = None
    train_on: Literal["generated", "cic", "both"] = "generated"
    test_on: Literal["generated", "cic"] = "generated"


@app.get("/api/meta")
def meta():
    return {
        "features": {lv: [{"key": f.key, "label": f.label, "group": f.group, "about": f.about}
                          for f in fs] for lv, fs in LEVELS.items()},
        "models": [{"key": k, "label": m.label, "kind": m.kind, "about": m.about} for k, m in MODELS.items()],
        "attacks": ATTACKS,
        "simulated": traffic_generator.ATTACKS,
        "cic": bench.has_cic(),
        "bert": pretrained_bert.installed(),
        "limits": {"upload_mb": MAX_UPLOAD // 2**20, "packets": MAX_PACKETS},
    }


@app.get("/api/guide")
def guide():
    return attack_guide(bench)


@app.get("/api/captures")
def captures():
    return bench.list_captures()


@app.post("/api/captures")
def upload(file: UploadFile):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD // 2**20} MB. Export a shorter part from Wireshark.")
    return bench.upload(data, Path(file.filename or "capture.pcap").name)


@app.delete("/api/captures/{cid}")
def remove(cid: str):
    bench.remove(cid)
    return {"removed": cid}


@app.get("/api/captures/{cid}/file")
def download(cid: str):
    if cid not in DEMOS:
        raise NotFound("Only the example captures can be downloaded.")
    return FileResponse(bench.pcap_path(cid), filename=f"{cid}.pcap", media_type="application/vnd.tcpdump.pcap")


@app.post("/api/train")
def train(r: TrainRequest):
    if r.mode == "count" and r.size < 10:
        raise ValueError("Use at least 10 packets per window.")
    if r.mode == "time" and r.size > 60:
        raise ValueError("Use windows of 60 seconds or less.")
    if r.holdout and r.holdout not in ATTACKS:
        raise ValueError("Unknown attack type.")
    return bench.train(r.level, r.mode, r.size, r.features, r.models, r.holdout, r.fpr, r.baseline,
                       r.train_on, r.test_on)


@app.get("/api/analyze")
def analyze(capture: str, experiment: str, model: str):
    return bench.analyze(capture, experiment, model)


@app.get("/api/alerts.csv")
def alerts_csv(capture: str, experiment: str, model: str):
    return Response(bench.alerts_csv(capture, experiment, model), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="anomalynet-alerts.csv"'})


@app.get("/api/detail")
def detail(capture: str, experiment: str, model: str, index: int):
    return bench.detail(capture, experiment, model, index)


class LiveRequest(BaseModel):
    source: str
    size: float = Field(2, ge=1, le=10)
    sensitivity: Literal["high", "balanced", "low"] = "balanced"
    learn: float = Field(0, ge=0, le=240, description="minutes of normal traffic to learn first")
    notify: bool = True
    speed: float = Field(1, ge=1, le=10)


@app.get("/api/live")
def live():
    return monitor.status()


@app.get("/api/live/sources")
def live_sources():
    return monitor.sources()


@app.post("/api/live/start")
def live_start(r: LiveRequest):
    return monitor.start(r.source, r.size, r.sensitivity, r.learn, r.notify, r.speed)


class InjectRequest(BaseModel):
    kind: str
    strength: float = Field(0.7, ge=0, le=1)


@app.post("/api/live/inject")
def live_inject(r: InjectRequest):
    return monitor.inject(r.kind, r.strength)


@app.post("/api/live/stop")
def live_stop():
    return monitor.stop()


@app.get("/api/live/alerts/{aid}")
def live_alert(aid: str):
    return monitor.alert(aid)


@app.delete("/api/live/alerts")
def live_clear():
    monitor.clear()
    return {"cleared": True}


@app.delete("/api/live/learned")
def live_forget():
    monitor.forget_learned()
    return {"removed": True}


@app.get("/api/second-opinion")
def second_opinion(capture: str, experiment: str, model: str, index: int):
    return bench.second_opinion(capture, experiment, model, index)


# After `npm run build` this one server also delivers the interface.
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True))
