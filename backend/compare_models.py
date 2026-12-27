"""Print the comparison table in the terminal.

python compare_models.py [--level packet] [--hide port_scan] [--train-on both] [--test-on cic]
python compare_models.py --unseen      hide every attack in turn and test on it
"""
import argparse
import time

from anomalynet.ml_models.model_list import MODELS
from anomalynet.workbench import Workbench

ap = argparse.ArgumentParser()
ap.add_argument("--level", default="window", choices=["window", "packet"])
ap.add_argument("--hide")
ap.add_argument("--train-on", default="generated", choices=["generated", "cic", "both"])
ap.add_argument("--test-on", default="generated", choices=["generated", "cic"])
ap.add_argument("--unseen", action="store_true")
a = ap.parse_args()
bench = Workbench()


def go(models, hide):
    return bench.train(a.level, "time", 2.0, [], models, hide, 0.01, None, a.train_on, a.test_on)


if a.unseen:
    keys = ["rf", "combined", "ocsvm"]
    known = {m["key"]: m for m in go(keys, None)["results"]}
    print(f"{'recall by attack':28}{'RF, shown':>12}{'RF, hidden':>12}{'Combined, hidden':>18}{'OCSVM':>9}")
    for k, v in known["rf"]["per_attack"].items():
        hidden = {m["key"]: m["per_attack"][k]["caught"] / v["total"] for m in go(keys, k)["results"]}
        print(f"{k:28}{v['caught'] / v['total']:12.0%}{hidden['rf']:12.0%}{hidden['combined']:18.0%}{hidden['ocsvm']:9.0%}")
else:
    t = time.time()
    r = go(list(MODELS), a.hide)
    print(f"{a.level} level, {r['summary']}, {time.time() - t:.1f}s")
    print(f"{'model':22}{'prec':>7}{'recall':>8}{'F1':>7}{'FPR':>8}{'PR-AUC':>8}{'fit ms':>9}")
    for m in r["results"]:
        print(f"{m['label']:22}{m['precision']:7.3f}{m['recall']:8.3f}{m['f1']:7.3f}{m['fpr']:8.4f}{m['pr_auc']:8.3f}{m['fit_ms']:9.0f}")
    print(f"\n{'recall by attack':24}" + "".join(f"{m['key']:>9}" for m in r["results"]) + "     rows")
    for k, v in r["results"][0]["per_attack"].items():
        print(f"{k:24}" + "".join(f"{m['per_attack'][k]['caught'] / v['total']:9.0%}" for m in r["results"]) + f"{v['total']:9}")
