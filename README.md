# AnomalyNet: Network Traffic Anomaly Detection Workbench

Upload a packet capture, and machine-learning models flag unusual traffic and explain why.

    PCAP -> preprocessing -> features -> model -> alerts + explanation
            (keep only the    (per packet
            needed fields)     or per window)

## Run it

Double-click `start.bat`, or:

    cd backend
    .venv\Scripts\python -m uvicorn anomalynet.api:app --port 8000

Then open http://127.0.0.1:8000. The first start generates the training captures, which can take up to three minutes.

`start-background.bat` starts it without a window, and `stop.bat` ends it. To start it with Windows, press Win+R, open
`shell:startup`, and put a shortcut to `start-background.bat` there, with `quiet` added after the path.

For frontend development, keep the backend running and use `npm run dev` in `frontend`.
After changing the frontend, run `npm run build` there.

Tests: `.venv\Scripts\python -m pytest` in `backend`.
Comparison table in the terminal: `.venv\Scripts\python report.py --hide retransmission_storm`.
Full evaluation on fresh captures (about five minutes): `.venv\Scripts\python evaluate.py`, which writes `docs/EVALUATION.md`.

## Live monitor

The monitor runs in the server, also when the page is closed. Every quarter window (0.5 s by default) it scores the
last 2 seconds. When several checks in a row are over the alert line it opens an alert, sends a Windows notification
and stores the strongest window with its explanation and packets.

    network adapter -> Npcap -> preprocessing -> last 2 s -> 39 features -> Combined model -> alert + notification

1. Install the free Npcap driver from https://npcap.com/#download (Windows only shows raw packets through a driver).
   Without it, the examples can still be replayed in real time.
2. Open "Live monitor", choose the adapter marked "in use", and let it **learn your normal traffic first**. On a real,
   busy Wi-Fi, every check was a false alarm before learning. Learn for an hour if you can: after only 5 minutes,
   ordinary bursts of traffic still raised about one alert a minute. Learn only while nothing is wrong, because it takes what it sees as normal.
3. After a restart of AnomalyNet it continues watching the same adapter.

| Sensitivity | Alert after |
|---|---|
| High | 2 checks in a row over 1.0 |
| Balanced (default) | 3 checks in a row over 1.25 |
| Low | 3 checks in a row over 2.0 |

**Demonstration.** While the monitor is watching, "Inject a simulated attack" mixes generated packets into what it reads,
for about 9 seconds. Nothing is sent over the network, and the alert is marked as simulated.

Measured results: `docs/LIVE.md`. To measure again: `.venv\Scripts\python evaluate_live.py`.

It sees what this computer sends and receives, plus broadcasts. It does not see traffic between other devices, unless
this computer is their gateway or hotspot. It reads about 20,000 packets a second; beyond that packets are lost
and the page says so. It only reports and never blocks anything. Alerts and learned traffic (addresses, ports and sizes,
no content) stay in `backend/data` on this computer.

## Packets or windows

- **Single packets** (25 features): size, TTL, flags, ports, retransmission or duplicate-ACK status and so on.
  Good for packets that are odd by themselves, such as illegal flag combinations. Floods of ordinary-looking
  packets and brute-force logins cannot be seen this way.
- **Windows** (39 features): a time span (1, 2, 5 or 10 s) or a number of packets (50, 100 or 250).
  Needed for problems that only show as a pattern: one retransmission is normal, 20 % is not.
  Many features describe the worst single host or connection, so one culprit is not averaged away.

A segment counts as a retransmission when the same sequence number and length were already seen on that
connection. A duplicate ACK repeats the previous ACK while data is still outstanding.

## What it looks for

SYN, UDP, ICMP, HTTP and fragment floods, DNS amplification, port scans (SYN, NULL, XMAS), host sweeps, SSH brute
force, Slowloris, DNS tunnels, data exfiltration, ARP spoofing, LAND attack, RST injection, and network faults:
retransmission storms, broadcast storms and zero-window stalls. Models that learn normal traffic only can also flag
types that are not on this list.

It cannot see: attacks hidden in the content of otherwise normal traffic (SQL injection, malware downloads),
anything inside encryption, and very slow attacks that look normal within one window.

## Models

| Model | Learns from |
|---|---|
| Isolation Forest, Local Outlier Factor, One-Class SVM, Z-score baseline, Autoencoder | normal traffic only |
| Variational Autoencoder, Deep SVDD (PyTorch) | normal traffic only |
| Random Forest, Logistic Regression | normal traffic and labeled attacks |
| Neural Network (PyTorch, three layers) | normal traffic and labeled attacks |
| Combined (default) | the loudest of its members, calibrated again |

- Scaling is fitted on normal training traffic only, and each feature is scaled by its own tail.
- The alert line comes from cross-validation: normal traffic is cut into consecutive blocks, and each block is
  scored by a model that has not seen it. Scores are rescaled so that 0 is typical and 1 is the alert line.
- Reported numbers come from separate captures with other hosts and attack strengths.
- Explanations swap one feature at a time with its typical value and measure the change in score.
- "Looks like" comes from a second classifier that only names the type of a window already flagged. It can only
  name types it was trained on.
- Isolation Forest stays far behind. Its trees pick features at random, and an attack that shows in 2 of 39
  features is rarely isolated early. It is kept because it is the usual reference method.

Results: `docs/EVALUATION.md`.

### Pretrained BERT from Hugging Face

"Second opinion" under an analyzed window asks a pretrained DistilBERT,
[rdpahalavan/bert-network-packet-flow-header-payload](https://huggingface.co/rdpahalavan/bert-network-packet-flow-header-payload)
(Apache 2.0), which its author trained on CIC-IDS2017 and UNSW-NB15. Download it once (263 MB):

    cd backend
    .venv\Scripts\python -m anomalynet.pretrained

- It reads single TCP packets that carry data, so it cannot judge SYN floods, scans, UDP, ICMP or ARP.
- It needs about 0.2 s per packet, so it reads at most 16 packets of a window and is not part of the live monitor.
- It did not recognize any attack packet in our generated captures (`docs/PRETRAINED.md`, made by `evaluate_bert.py`).
  The conversion is not the reason: 160 packets rebuilt from its own dataset gave exactly the original input text and
  the right label. The model does not carry over to other traffic, which is why AnomalyNet trains its own models.
- Testing it on CIC-IDS2017 would not be fair either, because it was trained on that dataset.

## Data, and its limits

**Generated traffic.** `backend/anomalynet/synth.py` writes labeled PCAP files. Training and test captures use
different seeds, but the same generator, so real traffic will be harder.

**CIC-IDS2017.** The public dataset (52 GB of PCAPs) can be imported in slices, about 2.6 GB of transfer:

    cd backend
    .venv\Scripts\python -m anomalynet.cic                      (from the Hugging Face mirror bencorn/CICIDS2017)
    .venv\Scripts\python -m anomalynet.cic --folder D:\cic2017   (from day files you already have)

An interrupted import continues where it stopped. Restart AnomalyNet afterwards, then choose the dataset under
"Train on" and "Test on". Labels follow the attack schedule of the dataset's authors (addresses and times). Of every
attack, an early part is used for training and a later part for testing.
SQL injection and the short infiltration steps are left out because they last only a minute or two.
Cite: Sharafaldin, Lashkari, Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
Characterization", ICISSP 2018.

**Your own network.** Upload an attack-free capture and choose it as "Your normal traffic" when training.

**Limits.** Uploads up to 100 MB and 400,000 packets; longer captures are cut and the page says so. Uploads stay on
this computer, in memory and in a temporary file, and are gone when you remove them or close AnomalyNet. Wi-Fi monitor-mode captures are not supported.

Only capture traffic on networks you own or have permission to monitor.

## Files

| Path | Purpose |
|---|---|
| `backend/anomalynet/capture.py` | PCAP reader and TCP state tracking |
| `backend/anomalynet/features.py` | packet and window features |
| `backend/anomalynet/synth.py` | labeled traffic generator |
| `backend/anomalynet/cic.py` | CIC-IDS2017 import |
| `backend/anomalynet/models.py` | the models, their common score, explanations |
| `backend/anomalynet/nets.py` | PyTorch neural networks |
| `backend/anomalynet/pretrained.py` | pretrained BERT: download, packet conversion, answers |
| `backend/anomalynet/training.py` | training, alert lines, evaluation |
| `backend/anomalynet/service.py`, `api.py` | captures, caching, HTTP API |
| `backend/anomalynet/live.py`, `sources.py`, `notify.py` | background monitor, network adapters and replay, notifications |
| `frontend/src/` | React interface |
