import pytest
from fastapi.testclient import TestClient

from anomalynet.api import app, bench
from anomalynet.pcap_reader import read_capture
from anomalynet.traffic_generator import ATTACKS, mixed

api = TestClient(app)


@pytest.fixture(scope="module")
def exp():
    r = api.post("/api/train", json={})
    assert r.status_code == 200, r.text
    return r.json()


def test_every_model_beats_guessing(exp):
    base = exp["summary"]["test_attacks"] / exp["summary"]["test_rows"]
    assert len(exp["results"]) == 11
    for m in exp["results"]:
        assert m["pr_auc"] > base + 0.2, m["label"]
        assert m["fpr"] < 0.05, m["label"]
        assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == exp["summary"]["test_rows"]


def test_retransmission_storm_is_explained_by_retransmissions(exp):
    q = {"capture": "demo-retransmissions", "experiment": exp["id"], "model": "zscore"}
    a = api.get("/api/analyze", params=q).json()
    hits = [r for r in a["rows"] if r["flagged"] and r["label"] == "retransmission_storm"]
    assert hits
    top = max(hits, key=lambda r: r["score"])
    d = api.get("/api/detail", params={**q, "index": top["i"]}).json()
    assert d["features"][0]["key"] in ("retrans_rate", "dupack_rate", "worst_retrans")
    assert any("Retransmission" in p["notes"] for p in d["packets"])


@pytest.mark.parametrize("model", ["iforest", "lof", "ocsvm", "zscore", "autoenc", "vae", "svdd", "rf", "logreg", "mlp",
                                   "combined"])
def test_every_model_explains_its_strongest_alert(exp, model):
    q = {"capture": "demo-mixed", "experiment": exp["id"], "model": model}
    rows = api.get("/api/analyze", params=q).json()["rows"]
    top = max(rows, key=lambda r: r["score"])
    d = api.get("/api/detail", params={**q, "index": top["i"]}).json()
    assert d["score"] > 1 and d["features"][0]["effect"] > 0.1


def test_upload_analyze_and_use_as_baseline(exp):
    data = bench.pcap_path("demo-normal").read_bytes()
    up = api.post("/api/captures", files={"file": ("mine.pcap", data)}).json()
    assert up["packets"] > 100
    r = api.get("/api/analyze", params={"capture": up["id"], "experiment": exp["id"], "model": "rf"}).json()
    assert r["truth"] is None and r["total"] > 0
    own = api.post("/api/train", json={"baseline": up["id"], "models": ["iforest"]})
    assert own.status_code == 200 and own.json()["summary"]["own_rows"] > 20


def test_holdout_attack_is_not_a_possible_guess():
    e = api.post("/api/train", json={"holdout": "syn_flood", "models": ["rf"]}).json()
    assert "syn_flood" not in bench.experiments[e["id"]].type_classifier.classes_
    assert "syn_flood" in e["results"][0]["per_attack"]


def test_packet_level(exp):
    e = api.post("/api/train", json={"level": "packet", "models": ["iforest", "rf"]}).json()
    q = {"capture": "demo-mixed", "experiment": e["id"], "model": "rf"}
    a = api.get("/api/analyze", params=q).json()
    assert a["shown"] <= 2500 < a["total"]
    d = api.get("/api/detail", params={**q, "index": a["rows"][50]["i"]}).json()
    assert sum(p["focus"] for p in d["packets"]) == 1


@pytest.mark.parametrize("body", [
    {"features": ["pps"]}, {"models": []}, {"holdout": "nope"}, {"mode": "count", "size": 2}])
def test_bad_training_requests(body):
    r = api.post("/api/train", json=body)
    assert r.status_code == 400 and r.json()["detail"]


def test_bad_upload_and_missing_ids():
    assert api.post("/api/captures", files={"file": ("a.pcap", b"nope")}).status_code == 400
    assert api.get("/api/analyze", params={"capture": "x", "experiment": "x", "model": "rf"}).status_code == 404
    assert api.get("/api/captures/test/file").status_code == 404


@pytest.mark.parametrize("kind", list(ATTACKS))
def test_blatant_attack_is_caught_even_when_never_shown(kind):
    """Every anomaly type at high strength, hidden from training, on fresh traffic."""
    e = api.post("/api/train", json={"holdout": kind, "models": ["combined"]}).json()
    data, labels = mixed(900 + list(ATTACKS).index(kind), [kind], 2, strength=0.9)
    bench.captures["probe"] = read_capture(data, "probe", labels)
    bench.rows = type(bench.rows)((k, v) for k, v in bench.rows.items() if k[0] != "probe")
    t = bench.analyze("probe", e["id"], "combined")["truth"]
    assert t["caught"] / t["attacks"] >= 0.6, t


def test_guide_explains_every_attack_with_measured_features():
    g = api.get("/api/guide").json()
    attacks = {a["key"]: a for a in g["attacks"]}
    assert set(ATTACKS) <= set(attacks) and len(g["features"]) == 39
    assert all(a["does"] and a["shows"] for a in attacks.values())
    top = {"syn_flood": "target_syns", "port_scan": "max_ports", "udp_flood": "udp_ports", "icmp_flood": "icmp_pps",
           "retransmission_storm": "retrans_rate", "dns_tunnel": "qname_len", "arp_spoof": "arp_conflicts",
           "host_sweep": "hosts_tried", "slowloris": "parallel", "land_attack": "land", "zero_window": "zero_win"}
    for kind, feature in top.items():
        assert attacks[kind]["changes"][0]["key"] == feature, kind


def test_every_attack_label_has_a_description():
    from anomalynet.attack_guide import ABOUT
    from anomalynet.workbench import ATTACKS as ALL
    assert set(ABOUT) == set(ALL)


def test_csv_and_removal():
    exp = api.post("/api/train", json={"models": ["combined"]}).json()
    data = bench.pcap_path("demo-retransmissions").read_bytes()
    cid = api.post("/api/captures", files={"file": ("r.pcap", data)}).json()["id"]
    q = {"capture": cid, "experiment": exp["id"], "model": "combined"}
    lines = api.get("/api/alerts.csv", params=q).text.strip().splitlines()
    assert len(lines) - 1 == api.get("/api/analyze", params=q).json()["flagged"] > 0
    assert api.delete(f"/api/captures/{cid}").status_code == 200
    assert api.get("/api/analyze", params=q).status_code == 404
    assert api.delete("/api/captures/demo-normal").status_code == 404


def test_other_host_names_are_refused():
    assert api.get("/api/meta", headers={"host": "evil.example"}).status_code == 400


def test_cic_needs_import_first():
    if not bench.has_cic():
        r = api.post("/api/train", json={"train_on": "cic"})
        assert r.status_code == 400 and "imported" in r.json()["detail"]
