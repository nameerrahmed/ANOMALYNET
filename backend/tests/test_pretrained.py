import numpy as np
import pytest
from fastapi.testclient import TestClient

from anomalynet.ml_models import pretrained_bert
from anomalynet.api import app, bench
from anomalynet.ml_models.deep_svdd import DeepSVDD
from anomalynet.ml_models.neural_network import DeepClassifier
from anomalynet.ml_models.variational_autoencoder import VariationalAutoencoder

api = TestClient(app)
rng = np.random.default_rng(0)
NORMAL, ODD = rng.normal(size=(800, 12)), rng.normal(size=(60, 12)) + 5


@pytest.mark.parametrize("net", [VariationalAutoencoder, DeepSVDD])
def test_networks_that_learn_normal_rows_only(net):
    model = net().fit(NORMAL[:600])
    assert np.median(model.score_samples(ODD)) < np.quantile(model.score_samples(NORMAL[600:]), 0.01)
    again = net().fit(NORMAL[:600])
    assert np.array_equal(model.score_samples(ODD), again.score_samples(ODD))
    assert np.isfinite(model.score_samples(np.full((1, 12), 1e6))).all()


def test_classifier_network():
    model = DeepClassifier().fit(np.vstack([NORMAL[:600], ODD[:30]]), np.r_[np.zeros(600), np.ones(30)])
    assert model.score_samples(ODD[30:]).max() < model.score_samples(NORMAL[600:]).min() + 1
    assert (model.score_samples(ODD[30:]) < 0).mean() > 0.95 and (model.score_samples(NORMAL[600:]) > 0).mean() > 0.95


@pytest.fixture(scope="module")
def exp():
    return api.post("/api/train", json={"models": ["zscore"]}).json()["id"]


def ask(exp, capture, index):
    return api.get("/api/second-opinion", params={"capture": capture, "experiment": exp, "model": "zscore", "index": index})


def test_packet_text_has_the_documented_shape():
    cap = bench.capture("demo-mixed")
    i = int(np.flatnonzero(pretrained_bert.usable(cap))[0])
    linktype, frames = bench._frames("demo-mixed", {int(cap.frame[i])})
    text = pretrained_bert.as_text(cap, i, frames[int(cap.frame[i])], linktype).split()
    assert len(text) == 513 and text[3] == text[12] == "-1"
    assert text[4:6] == [str(int(cap.cols[k][i])) for k in ("sport", "dport")]
    assert text[7] == str(int(cap.cols["payload"][i])) and text[8] == str(int(cap.cols["ttl"][i]))
    assert pretrained_bert.as_text(cap, i, b"junk", 1) is None


@pytest.mark.skipif(not pretrained_bert.installed(), reason="pretrained model not downloaded")
def test_second_opinion(exp):
    r = ask(exp, "demo-mixed", 3)
    assert r.status_code == 200, r.text
    r = r.json()
    assert 0 < r["asked"] <= pretrained_bert.MAX_PACKETS and sum(x["count"] for x in r["labels"]) == r["asked"]
    up = api.post("/api/captures", files={"file": ("m.pcap", bench.pcap_path("demo-mixed").read_bytes())}).json()["id"]
    assert ask(exp, up, 3).json()["labels"] == r["labels"]
    assert ask(exp, up, 99999).status_code == 404
    api.delete(f"/api/captures/{up}")
    assert up not in bench.files and ask(exp, up, 3).status_code == 404


def test_missing_model_is_explained(exp, monkeypatch):
    monkeypatch.setattr(pretrained_bert, "installed", lambda: False)
    r = ask(exp, "demo-mixed", 3)
    assert r.status_code == 400 and "README" in r.json()["detail"]
