# Background monitor: measured results

Simulated traffic with new seeds: 4 hours of normal traffic and 162 attacks. 2 s windows, checked every 0.5 s. Written by `backend/evaluate_live.py`.

| Sensitivity | Attacks caught | Median delay | 90 % within | Right type | False alerts per hour | Alerts per caught attack |
|---|---|---|---|---|---|---|
| high | 160 of 162 | 0.9 s | 1.6 s | 99% | 7.0 | 1.00 |
| balanced | 159 of 162 | 1.4 s | 2.1 s | 99% | 2.2 | 1.00 |
| low | 156 of 162 | 1.5 s | 2.6 s | 99% | 1.5 | 1.00 |

Missed attacks:

- high: Port scan (1), Zero-window stall (1)
- balanced: Port scan (1), Zero-window stall (1), Retransmission storm (1)
- low: Data exfiltration (2), Zero-window stall (1), Retransmission storm (2), SSH brute force (1)

Delay is measured from the first attack packet and leaves out up to 0.3 s for collecting packets.
Real networks are more varied than this generator. Expect more false alerts there, and let the monitor learn your normal traffic first.
