"""MODEL: pretrained BERT (a second opinion, not a detector that you can choose)

Second opinion from a pretrained Hugging Face model: a DistilBERT that reads single packets as text.

Model: rdpahalavan/bert-network-packet-flow-header-payload (Apache 2.0), trained by its author on
CIC-IDS2017 and UNSW-NB15. It is used as published, without any training on our traffic.

It only knows TCP packets that carry data. A packet becomes a line of numbers:
    forward packets/s, backward packets/s, bytes/s, -1,
    source port, destination port, IP length, payload length, TTL, ToS, TCP header length, flags, -1,
    500 payload bytes (-1 where the payload is shorter)

Download it once with:  python -m anomalynet.ml_models.pretrained_bert
"""
from __future__ import annotations

import hashlib
import shutil
import threading
import urllib.request

import dpkt
import numpy as np

from ..paths import DATA
from ..pcap_reader import ACK, FIN, PSH, Capture, network_layer

NAME = "rdpahalavan/bert-network-packet-flow-header-payload"
REVISION = "5ab34cc8daa62db9001c520ef6265d98d380c837"
SHA256 = "71b8ed2ff231901109c0de64f66590ec303ab198c2d07f66e8d476ed7f878723"
FOLDER = DATA / "bert"  # backend/data/bert
PAYLOAD = 500
MAX_PACKETS = 16  # about 0.2 s each on a laptop processor

_lock = threading.Lock()
_loaded = None


def installed() -> bool:
    return (FOLDER / "model.safetensors").exists()


def _flag_code(flags: int) -> int:
    """The dataset stores flags as a number without explaining it. Its samples fit this order: A, FA, FPA, PA."""
    if flags & FIN:
        return 2 if flags & PSH else 1
    return 3 if flags & PSH else 0


def usable(cap: Capture) -> np.ndarray:
    """Packets the model was made for: TCP with data."""
    c = cap.cols
    return (c["proto"] == 6) & (c["payload"] > 0) & ((c["flags"].astype(int) & ACK) > 0)


def _flow_rates(cap: Capture, i: int) -> tuple[int, int, int]:
    """Packets per second in both directions and bytes per second of the packet's connection."""
    c = cap.cols
    ends = (cap.src[i], c["sport"][i], cap.dst[i], c["dport"][i])
    tcp = c["proto"] == 6
    one = tcp & (cap.src == ends[0]) & (c["sport"] == ends[1]) & (cap.dst == ends[2]) & (c["dport"] == ends[3])
    two = tcp & (cap.src == ends[2]) & (c["sport"] == ends[3]) & (cap.dst == ends[0]) & (c["dport"] == ends[1])
    both = np.flatnonzero(one | two)
    if two[both[0]]:  # forward is the direction of the first packet
        one, two = two, one
    seconds = max(float(np.ptp(c["ts"][both])), 1e-6)
    size = float((c["length"][both] - 14).sum())
    return int(one.sum() / seconds), int(two.sum() / seconds), int(size / seconds)


def as_text(cap: Capture, i: int, frame: bytes, linktype: int) -> str | None:
    """One packet in the model's language. None when the frame holds no TCP data."""
    try:
        ip = network_layer(linktype, frame)
        tcp = ip.data
    except Exception:
        return None
    if not isinstance(tcp, dpkt.tcp.TCP) or not len(tcp.data):
        return None
    v4 = isinstance(ip, dpkt.ip.IP)
    payload = int(cap.cols["payload"][i])
    head = [*_flow_rates(cap, i), -1, tcp.sport, tcp.dport, (ip.len if v4 else 40 + ip.plen) or payload + 40, payload,
            ip.ttl if v4 else ip.hlim, ip.tos if v4 else 0, tcp.off, _flag_code(tcp.flags), -1]
    data = list(bytes(tcp.data)[:PAYLOAD])
    return " ".join(map(str, head + data + [-1] * (PAYLOAD - len(data))))


def _load():
    global _loaded
    with _lock:
        if _loaded is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # slow to import
            _loaded = (AutoTokenizer.from_pretrained(FOLDER, local_files_only=True),
                       AutoModelForSequenceClassification.from_pretrained(
                           FOLDER, local_files_only=True, use_safetensors=True).eval())
        return _loaded


def classify(texts: list[str]) -> list[tuple[str, float]]:
    """(label, probability) for every packet text."""
    import torch
    tokenizer, model = _load()
    out = []
    for start in range(0, len(texts), 8):
        batch = tokenizer(texts[start:start + 8], truncation=True, max_length=512, padding=True, return_tensors="pt")
        with torch.inference_mode():
            p = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.softmax(-1)
        out += [(model.config.id2label[int(k)], float(v)) for v, k in zip(*p.max(-1))]
    return out


def download():
    """Fetch the published files once, check them, and keep the weights in a format that cannot hold code."""
    import torch
    from safetensors.torch import save_file
    FOLDER.mkdir(parents=True, exist_ok=True)
    weights = FOLDER / "pytorch_model.bin"
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
                 weights.name):
        if installed() and (FOLDER / name).exists():
            continue
        print("Downloading", name, flush=True)
        url = f"https://huggingface.co/{NAME}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=60) as web, (FOLDER / name).open("wb") as f:
            shutil.copyfileobj(web, f)
    if weights.exists():
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                weights.unlink()
                raise SystemExit("The downloaded weights are not the expected file. Nothing was installed.")
        tensors = torch.load(weights, map_location="cpu", weights_only=True)
        save_file({k: v.contiguous().clone() for k, v in tensors.items()}, FOLDER / "model.safetensors",
                  metadata={"format": "pt"})
        weights.unlink()
    print("Pretrained BERT is ready. Restart AnomalyNet to use it.")


if __name__ == "__main__":
    # Run the importable copy, so that the module is not loaded twice.
    from anomalynet.ml_models.pretrained_bert import download as run
    run()
