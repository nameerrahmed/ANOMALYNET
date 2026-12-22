"""HTTP API and local workbench entry point."""

import logging
import subprocess
import sys
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

import pandas as pd
import joblib
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from experiments import compare_models, ranked_alerts, read_csv, read_labeled_csv, scan_traffic, train_uploaded_data
from experiments import SUPERVISED_MODELS, fit_reference_classifier, fit_scan_reference, scan_alert_page, scan_uploaded_batch
from experiments import export_scan_alerts, validate_labeled_data
from preprocess import NetworkDataProcessor
from threading import Event, Thread
from time import monotonic
import live_history
from experiments import explain_alerts
from captures import CAPTURE_SUFFIXES, capture_window, interfaces, read_capture

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"
SAMPLE_FILE = "sample_network_traffic.csv"
TRAINING_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"
MAX_UPLOAD_BYTES = 64 * 1024 * 1024

logger = logging.getLogger(__name__)
app = FastAPI(title="ANOMALYNET API", version="1.0.0")
app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame
    info: dict


@dataclass(frozen=True)
class Evaluation:
    results: dict
    alerts: dict
    model: object
    processor: NetworkDataProcessor

    def scan_info(self):
        return {
            "model_type": self.results["model_type"],
            "model_name": self.results["metrics"]["model_name"],
            "features": self.processor.feature_names,
        }


@dataclass
class Workbench:
    dataset: Dataset | None = None
    evaluation: Evaluation | None = None


state = Workbench()
state_lock = Lock()
reference_lock = Lock()
reference_models = {}
latest_scan_alerts = None
monitor_lock = Lock()
monitor = None
CAPTURE_FEATURES = ("proto", "dur", "spkts", "dpkts", "sbytes", "dbytes", "smean", "dmean", "rate")


class TrainingRequest(BaseModel):
    model_type: Literal[
        "isolation_forest", "one_class_svm", "random_forest", "gradient_boosting"
    ] = "isolation_forest"
    contamination: Annotated[float, Field(gt=0, le=0.5)] = 0.05


def now():
    return datetime.now(timezone.utc).isoformat()


def activate_dataset(frame, filename):
    counts = frame["label"].value_counts()
    info = {
        "filename": filename,
        "records": len(frame),
        "columns": len(frame.columns),
        "normal": int(counts[0]),
        "anomalies": int(counts[1]),
        "uploaded_at": now(),
    }
    with state_lock:
        state.dataset = Dataset(frame, info)
        state.evaluation = None
    return {"success": True, "message": "Dataset loaded", "dataset_info": info}


def current_evaluation():
    with state_lock:
        evaluation = state.evaluation
    if evaluation is None:
        raise HTTPException(status_code=400, detail="Train a model on the active dataset first.")
    return evaluation


@app.get("/")
def root():
    return {"status": "online", "service": "ANOMALYNET API", "version": app.version, "timestamp": now()}


@app.get("/app", include_in_schema=False)
def workbench():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/status")
def get_status():
    with state_lock:
        dataset = state.dataset
        evaluation = state.evaluation
    return {
        "dataset_loaded": dataset is not None,
        "dataset_records": dataset.info["records"] if dataset else 0,
        "dataset_info": dataset.info if dataset else None,
        "model_trained": evaluation is not None,
        "model_type": type(evaluation.model).__name__ if evaluation else None,
        "scan_model": evaluation.scan_info() if evaluation else None,
        "sample_available": (DATA_DIR / SAMPLE_FILE).is_file(),
        "benchmark_available": all((DATA_DIR / name).is_file() for name in (TRAINING_FILE, TEST_FILE)),
    }


def validate_csv_upload(file):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Choose a CSV file.")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Choose a CSV no larger than 64 MiB.")
    return filename


def read_traffic(file, labels=None):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        validate_csv_upload(file)
        if labels is not None:
            raise ValueError("Include labels directly in a CSV traffic file.")
        return filename, read_csv(file.file)
    if suffix not in CAPTURE_SUFFIXES:
        raise ValueError("Choose a CSV, PCAP, PCAPNG or CAP file.")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Choose a capture no larger than 64 MiB.")
    frame = read_capture(file.file, filename)
    if frame.empty:
        raise ValueError("The capture contains no readable IPv4 or IPv6 flows.")
    if labels is not None:
        validate_csv_upload(labels)
        annotations = read_csv(labels.file)
        if not {"first_packet", "label"}.issubset(annotations.columns) or annotations["first_packet"].duplicated().any():
            raise ValueError("The label CSV needs one first_packet and label per extracted flow.")
        if set(annotations["first_packet"]) != set(frame["first_packet"]):
            raise ValueError("The label CSV must match every first_packet value in this capture.")
        frame = frame.merge(annotations[["first_packet", "label"]], on="first_packet", validate="one_to_one")
    return filename, frame


def match_capture_reference(reference, target):
    features = [column for column in CAPTURE_FEATURES if column in reference and column in target]
    if len(features) < 2:
        raise ValueError("The capture and reference must share at least two supported flow measurements.")
    # Use a shared subset of measured features without inventing unavailable UNSW columns.
    return reference.loc[:, features + (["label"] if "label" in reference else [])]


@app.post("/api/upload")
def upload_dataset(file: Annotated[UploadFile, File()], labels: Annotated[UploadFile | None, File()] = None):
    try:
        filename, frame = read_traffic(file, labels)
        validate_labeled_data(frame, require_split=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return activate_dataset(frame, filename)


@app.post("/api/sample")
def load_sample():
    path = DATA_DIR / SAMPLE_FILE
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The generated sample CSV is missing. Upload a labeled CSV instead.")
    try:
        frame = read_labeled_csv(path, require_split=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return activate_dataset(frame, path.name)


@app.post("/api/train")
def train_model(request: TrainingRequest):
    with state_lock:
        dataset = state.dataset
    if dataset is None:
        raise HTTPException(status_code=400, detail="Upload a labeled CSV or load the sample first.")

    try:
        model, metrics, labels, processor = train_uploaded_data(
            dataset.frame, request.model_type, request.contamination
        )
        alerts = ranked_alerts(dataset.frame, labels, metrics)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    results = {
        "model_type": request.model_type,
        "contamination": request.contamination,
        "metrics": metrics,
        "trained_at": now(),
    }
    with state_lock:
        if state.dataset is not dataset:
            raise HTTPException(status_code=409, detail="The active dataset changed during training. Train again.")
        MODELS_DIR.mkdir(exist_ok=True)
        temporary_file = MODELS_DIR / f".{uuid4().hex}.tmp"
        try:
            model.save_model(temporary_file)
            temporary_file.replace(MODELS_DIR / f"{request.model_type}.pkl")
        except OSError as exc:
            logger.exception("Could not save the trained model")
            raise HTTPException(status_code=500, detail="Could not save the trained model.") from exc
        finally:
            temporary_file.unlink(missing_ok=True)
        evaluation = Evaluation(results, alerts, model, processor)
        state.evaluation = evaluation

    return {
        "success": True,
        "message": f"{metrics['model_name']} trained successfully",
        "metrics": metrics,
        "training_time": metrics["training_time"],
        "scan_model": evaluation.scan_info(),
    }


@app.get("/api/results")
def get_results():
    return {"success": True, "results": current_evaluation().results}


@app.post("/api/predict")
def predict_anomalies():
    return {"success": True, **current_evaluation().alerts}


@app.post("/api/scan")
def scan_uploaded_traffic(file: Annotated[UploadFile, File()]):
    evaluation = current_evaluation()
    try:
        filename, frame = read_traffic(file)
        alerts = scan_traffic(frame, evaluation.model, evaluation.processor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"success": True, "filename": filename, **evaluation.scan_info(), **alerts}


def reference_classifier(model_type):
    path = DATA_DIR / TRAINING_FILE
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Place {TRAINING_FILE} in the data folder to use this classifier.")
    key = (path, path.stat().st_mtime_ns, model_type)
    with reference_lock:
        if model_type not in reference_models or reference_models[model_type][0] != key:
            reference_models[model_type] = (key, fit_reference_classifier(path, model_type))
        return reference_models[model_type][1]


@app.post("/api/scan/automatic")
def scan_without_training(
    file: Annotated[UploadFile, File()],
    model_type: Annotated[Literal[
        "isolation_forest", "one_class_svm", "random_forest", "gradient_boosting"
    ], Form()] = "isolation_forest",
    reference: Annotated[UploadFile | None, File()] = None,
    reference_labels: Annotated[UploadFile | None, File()] = None,
):
    try:
        filename, frame = read_traffic(file)
        reference_name = None
        if reference_labels is not None and reference is None:
            raise ValueError("Choose the reference capture that the label CSV describes.")
        if reference is not None or model_type in SUPERVISED_MODELS:
            capture_input = Path(filename).suffix.lower() in CAPTURE_SUFFIXES
            if reference is not None:
                reference_name, reference_frame = read_traffic(reference, reference_labels)
                if capture_input or Path(reference_name).suffix.lower() in CAPTURE_SUFFIXES:
                    reference_frame = match_capture_reference(reference_frame, frame)
                model, processor = fit_scan_reference(reference_frame, model_type)
            elif capture_input:
                training_path = DATA_DIR / TRAINING_FILE
                if not training_path.is_file():
                    raise HTTPException(status_code=404, detail="Add the UNSW-NB15 training CSV or choose your own labeled reference.")
                reference_frame = match_capture_reference(read_labeled_csv(training_path), frame)
                reference_frame = reference_frame.drop(columns=["rate"], errors="ignore")
                model, processor = fit_scan_reference(reference_frame, model_type)
            else:
                model, processor = reference_classifier(model_type)
            scan = {
                "model_name": {
                    "isolation_forest": "Isolation Forest", "one_class_svm": "One-Class SVM",
                    "random_forest": "Random Forest", "gradient_boosting": "Gradient Boosting",
                }[model_type],
                "features": processor.feature_names,
                **scan_traffic(frame, model, processor, summarize=True),
            }
        else:
            scan = scan_uploaded_batch(frame, model_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return publish_scan(scan, filename, model_type, reference_name or (TRAINING_FILE if model_type in SUPERVISED_MODELS else filename))


def publish_scan(scan, filename, model_type, reference_name):
    global latest_scan_alerts
    rows = scan.pop("flagged_rows")
    scan_id = uuid4().hex
    with state_lock:
        latest_scan_alerts = (scan_id, rows)
    return {
        "success": True,
        "filename": filename,
        "model_type": model_type,
        "reference_filename": reference_name,
        "scan_id": scan_id,
        "top_anomalies": scan_alert_page(rows, 0, 50),
        **scan,
    }


@app.post("/api/capture/convert")
def convert_capture(file: Annotated[UploadFile, File()]):
    try:
        _, frame = read_traffic(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamingResponse(iter([frame.to_csv(index=False)]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="traffic-flows.csv"'})


@app.get("/api/monitor/interfaces")
def monitor_interfaces():
    try:
        return {"interfaces": interfaces()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@lru_cache(maxsize=1)
def load_live_bundle(path, modified):
    return joblib.load(path)


def live_bundle():
    path = MODELS_DIR / "live_models.joblib"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="Pretrained live models are missing. Run backend/pretrain_live.py once before monitoring.")
    try:
        return load_live_bundle(path, path.stat().st_mtime_ns)
    except (OSError, ValueError, ImportError) as exc:
        raise HTTPException(status_code=503, detail="Unable to load the saved live models. Regenerate them offline.") from exc


@app.get("/api/monitor/history")
def monitor_history(offset: int = 0):
    return live_history.history(offset=max(0, offset))


@app.get("/api/monitor/models")
def monitor_models():
    bundle = live_bundle()
    return {
        "recommended": bundle["recommended"],
        "test_records": bundle["test_records"],
        "models": {name: entry["metrics"] for name, entry in bundle["models"].items()},
    }


@app.post("/api/monitor/review/{incident}")
def review_incident(incident: int, verdict: Literal["Expected", "Suspicious", "Unsure", "Unreviewed"]):
    with live_history.closing(live_history.connect()) as db, db:
        if not db.execute("SELECT 1 FROM incidents WHERE rowid=?", (incident,)).fetchone():
            raise HTTPException(404, "Unknown incident")
        db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?)", (incident, verdict))
    return {"verdict": verdict}


@app.get("/api/monitor/comparison")
def reviewed_comparison():
    with live_history.closing(live_history.connect()) as db:
        return [dict(row) for row in db.execute("""
            SELECT verdict, COUNT(*) AS groups_count, SUM(total) AS flows,
                   SUM(rf) AS random_forest, SUM(mlp) AS mlp
            FROM votes JOIN reviews USING (incident)
            WHERE verdict IN ('Expected','Suspicious') GROUP BY verdict""")]


def monitor_worker(session):
    try:
        while not session["stop"].is_set():
            started = monotonic()
            result = capture_and_score(session["id"])
            with monitor_lock:
                for key in ("packets", "flows", "alerts", "review"):
                    session["totals"][key] += result.get(key, 0)
                session["totals"]["analysis_seconds"] = result.get("analysis_seconds", 0)
                session["totals"]["windows"] += 1
                session["totals"]["window_seconds"] = round(monotonic() - started, 2)
    except Exception as exc:
        with monitor_lock:
            session["error"] = str(exc)
    finally:
        session["done"].set()


@app.get("/api/monitor/status")
def live_status():
    with monitor_lock:
        if not monitor:
            return {"state": "idle"}
        return {**monitor["totals"], "id": monitor["id"], "model": monitor["model_type"],
                "interface": monitor["interface"], "error": monitor.get("error"),
                "state": "stopped" if monitor["done"].is_set() else "running"}


@app.post("/api/monitor/start")
def start_monitor(
    interface: Annotated[str, Form()],
    model_type: Annotated[Literal[
        "isolation_forest", "one_class_svm", "random_forest", "gradient_boosting", "mlp"
    ], Form()] = "random_forest",
):
    global monitor
    if interface not in {item["id"] for item in monitor_interfaces()["interfaces"]}:
        raise HTTPException(status_code=400, detail="Select an available capture interface.")
    bundle = live_bundle()["models"][model_type]
    session = {
        "id": uuid4().hex, "interface": interface, "model_type": model_type,
        "model": bundle["model"], "processor": bundle["processor"],
        "threshold": bundle["threshold"], "capturing": False,
    }
    with monitor_lock:
        if monitor and not monitor["done"].is_set():
            raise HTTPException(409, "A monitor is already running.")
        session.update(stop=Event(), done=Event(), totals=dict(packets=0, flows=0, alerts=0, review=0, windows=0, window_seconds=0))
        monitor = session
        Thread(target=monitor_worker, args=(session,), daemon=True).start()
    if sys.platform == "win32":
        try:
            subprocess.Popen(["powershell.exe", "-NoProfile", "-STA", "-WindowStyle", "Hidden",
                              "-File", str(ROOT / "backend" / "monitor_tray.ps1"), session["id"]],
                             creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError:
            logging.exception("Unable to start monitoring tray icon")
    return {"monitor_id": session["id"]}


def capture_and_score(monitor_id: str):
    with monitor_lock:
        session = monitor
        if not session or session["id"] != monitor_id:
            raise HTTPException(status_code=404, detail="Monitoring has stopped.")
        if session["capturing"]:
            raise HTTPException(status_code=409, detail="A capture is already running.")
        session["capturing"] = True
    try:
        frame = capture_window(session["interface"])
        with monitor_lock:
            if monitor is not session:
                return {"state": "stopped"}
        if frame.empty:
            return {"state": "waiting", "flows": 0, "packets": 0, "alerts": 0, "top_anomalies": []}
        analysis_started = monotonic()
        scan = scan_traffic(
            frame, session["model"], session["processor"],
            summarize=True, score_threshold=session["threshold"],
        )
        rows, scores, model, processor = scan["flagged_rows"]
        signals = explain_alerts(rows, scores, model, processor) if len(rows) else []
        flagged = {index: (f"Strongest measured signal was {signal['feature']} ({signal['value']}, training reference {signal['reference_value']})." if signal else "Several measurements contributed.") for index, signal in zip(rows.index, signals)}
        predictions = {}
        for name in ("random_forest", "mlp"):
            entry = live_bundle()["models"][name]
            predictions[name] = entry["model"].score(entry["processor"].transform(frame)) <= entry["threshold"]
        review = live_history.record(session["id"], frame, flagged, predictions)
        return {
            "analysis_seconds": round(monotonic() - analysis_started, 3), "review": review, "state": "monitoring", "flows": len(frame),
            "packets": int((frame["spkts"] + frame["dpkts"]).sum()), "alerts": scan["anomalies_detected"],
            "top_anomalies": [],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        with monitor_lock:
            session["capturing"] = False


@app.post("/api/monitor/{monitor_id}/stop")
def stop_monitor(monitor_id: str):
    global monitor
    with monitor_lock:
        if not monitor or monitor["id"] != monitor_id:
            raise HTTPException(404, "Unknown monitoring session.")
        session = monitor
        session["stop"].set()
    session["done"].wait()
    with live_history.closing(live_history.connect()) as db:
        groups = db.execute("""
            SELECT severity, kind, action, COUNT(*) AS groups_count,
                   SUM(occurrences) AS flows FROM incidents WHERE session = ?
            GROUP BY severity, kind, action
            ORDER BY CASE severity WHEN 'High' THEN 1 WHEN 'Medium' THEN 2
                WHEN 'Review' THEN 3 ELSE 4 END, flows DESC
        """, (monitor_id,)).fetchall()
    return {**session["totals"], "error": session.get("error"), "state": "stopped", "activity": [dict(row) for row in groups]}


def scan_rows(scan_id):
    with state_lock:
        latest = latest_scan_alerts
    if latest is None or latest[0] != scan_id:
        raise HTTPException(status_code=404, detail="This scan has been replaced. Scan the file again to review its alerts.")
    return latest[1]


@app.get("/api/scan/{scan_id}/alerts")
def scan_alerts(scan_id: str, offset: Annotated[int, Query(ge=0)] = 0):
    return {"alerts": scan_alert_page(scan_rows(scan_id), offset, 50)}


@app.get("/api/scan/{scan_id}/export")
def download_scan_alerts(scan_id: str):
    return StreamingResponse(
        export_scan_alerts(scan_rows(scan_id)),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="flagged-traffic.csv"'},
    )


@app.post("/api/benchmark")
def compare_benchmark_models():
    train_path = DATA_DIR / TRAINING_FILE
    test_path = DATA_DIR / TEST_FILE
    if not train_path.is_file() or not test_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Place {TRAINING_FILE} and {TEST_FILE} in the data folder.",
        )
    try:
        return {"success": True, **compare_models(train_path, test_path)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models")
def list_models():
    models = [
        {"name": path.name, "size_kb": path.stat().st_size / 1024}
        for path in sorted(MODELS_DIR.glob("*.pkl"))
    ]
    return {"success": True, "models": models}


if __name__ == "__main__":
    import uvicorn

    print("Workbench: http://localhost:8000/app")
    uvicorn.run(app, host="127.0.0.1", port=8000)
