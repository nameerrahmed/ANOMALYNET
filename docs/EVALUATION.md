# Evaluation on fresh captures

Made by `backend/evaluate.py`. 5 generated capture pairs whose seeds are used nowhere else. Each pair holds two episodes of all 18 anomaly types at random strength, plus 15 minutes of normal traffic. False-alarm target: 1 %. Values are the mean, with the lowest and highest capture in brackets.

## Models, windows of 2 seconds

| Model | Anomalies caught | False alarms |
|---|---|---|
| Isolation Forest | 3.9% (1.9% to 6.2%) | 0.9% (0.8% to 1.0%) |
| Local Outlier Factor | 92.1% (88.0% to 95.0%) | 1.0% (0.8% to 1.2%) |
| One-Class SVM | 91.4% (85.6% to 95.0%) | 0.3% (0.2% to 0.5%) |
| Z-score baseline | 92.2% (86.6% to 95.9%) | 1.0% (0.6% to 1.5%) |
| Autoencoder | 90.9% (84.7% to 94.5%) | 0.4% (0.0% to 0.9%) |
| Variational Autoencoder | 94.2% (91.9% to 95.9%) | 0.9% (0.6% to 1.4%) |
| Deep SVDD | 89.9% (83.7% to 94.0%) | 0.5% (0.2% to 0.9%) |
| Random Forest | 85.9% (83.0% to 91.7%) | 0.3% (0.2% to 0.5%) |
| Logistic Regression | 86.2% (83.0% to 92.2%) | 0.9% (0.6% to 1.3%) |
| Neural Network | 95.9% (94.4% to 96.8%) | 1.8% (1.1% to 2.4%) |
| Combined | 92.8% (89.0% to 95.4%) | 0.5% (0.3% to 0.9%) |

## Window size, Combined model

| Window | Anomalies caught | False alarms |
|---|---|---|
| 1 s | 93.3% (88.3% to 97.1%) | 0.9% (0.7% to 1.2%) |
| 2 s | 92.8% (89.0% to 95.4%) | 0.5% (0.3% to 0.9%) |
| 5 s | 89.3% (84.1% to 95.2%) | 1.0% (0.4% to 1.3%) |
| 10 s | 89.0% (85.5% to 91.5%) | 1.4% (0.0% to 2.9%) |
| 50 packets | 94.0% (91.9% to 95.3%) | 1.2% (0.9% to 1.5%) |
| 100 packets | 95.0% (92.9% to 96.6%) | 1.2% (0.7% to 1.6%) |
| 250 packets | 94.4% (92.6% to 96.8%) | 1.6% (1.2% to 2.3%) |

## Each anomaly, shown in training or hidden from it

| Anomaly | Windows | Combined, shown | Combined, hidden | Random Forest, shown | Random Forest, hidden |
|---|---|---|---|---|---|
| SYN flood | 61 | 97% | 97% | 100% | 98% |
| Port scan | 63 | 100% | 100% | 98% | 94% |
| UDP flood | 63 | 100% | 100% | 95% | 87% |
| ICMP flood | 62 | 98% | 98% | 97% | 84% |
| Retransmission storm | 54 | 80% | 76% | 78% | 22% |
| SSH brute force | 56 | 68% | 62% | 71% | 64% |
| DNS tunnel | 62 | 100% | 100% | 89% | 71% |
| ARP spoofing | 50 | 100% | 100% | 98% | 0% |
| Host sweep | 52 | 96% | 96% | 87% | 79% |
| HTTP flood | 66 | 91% | 91% | 91% | 91% |
| Slowloris | 64 | 91% | 91% | 91% | 80% |
| Fragment flood | 58 | 71% | 71% | 60% | 34% |
| DNS amplification | 58 | 100% | 100% | 69% | 28% |
| LAND attack | 50 | 100% | 100% | 100% | 100% |
| RST injection | 55 | 100% | 100% | 78% | 20% |
| Data exfiltration | 68 | 84% | 84% | 82% | 1% |
| Broadcast storm | 54 | 100% | 100% | 80% | 54% |
| Zero-window stall | 51 | 98% | 98% | 80% | 4% |

The type shown next to an alert is right for 95.7% of anomaly windows.

These numbers describe simulated traffic made by the same generator as the training data. They do not predict results on a real network.
