# Pretrained BERT compared with our models

Model: `rdpahalavan/bert-network-packet-flow-header-payload`, used as published. Written by `backend/evaluate_bert.py`.

Same 294 TCP packets with data for every model (144 from attacks), taken from new generated captures. All models judge single packets, which is harder than judging windows.

| Model | Attack packets flagged | Normal packets flagged |
|---|---|---|
| Pretrained BERT | 0% | 1% |
| Isolation Forest | 0% | 0% |
| Local Outlier Factor | 28% | 0% |
| One-Class SVM | 17% | 1% |
| Z-score baseline | 17% | 0% |
| Autoencoder | 8% | 0% |
| Variational Autoencoder | 17% | 0% |
| Deep SVDD | 2% | 1% |
| Random Forest | 40% | 0% |
| Logistic Regression | 14% | 0% |
| Neural Network | 22% | 5% |
| Combined | 17% | 0% |

## By attack

| Attack | Packets | Flagged by BERT | Most common answer |
|---|---|---|---|
| Data exfiltration | 24 | 0% | Normal (24) |
| HTTP flood | 24 | 0% | Normal (24) |
| Normal traffic | 150 | 1% | Normal (149) |
| Retransmission storm | 24 | 0% | Normal (24) |
| Slowloris | 24 | 0% | Normal (24) |
| SSH brute force | 24 | 0% | Normal (24) |
| Zero-window stall | 24 | 0% | Normal (24) |

Not judged, because these attacks have no TCP packets with data: SYN flood, Port scan, UDP flood, ICMP flood, DNS tunnel, ARP spoofing, Host sweep, Fragment flood, DNS amplification, LAND attack, RST injection, Broadcast storm.

The generated captures keep the first 320 bytes of each packet and fill payloads with made-up content, while the model learned from real payloads of other networks. The table shows how badly a model can carry over to traffic it was not trained on. It is not a verdict on the model within its own datasets.
