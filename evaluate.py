"""按验证集宏 F1 加载各组最佳权重，保存逐条预测。加 --control 时包含随机冻结组。"""
import argparse
import csv
import json

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from common import CACHE, RESULTS, WEIGHTS, LABELS
from model import load_model
from train import classify, load_split, MODES


def write_json(name, obj):
    (RESULTS / f"{name}.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def paired_comparison(random_ok, word_ok):
    # 同一条测试标题在两个模型中成对出现，每次重采样也按同一对来取。
    difference = word_ok.astype(int) - random_ok.astype(int)
    rng = np.random.default_rng(42)
    samples = [rng.choice(difference, len(difference)).mean() for _ in range(2000)]
    return {
        "both_correct": int((random_ok & word_ok).sum()),
        "only_random": int((difference == -1).sum()),
        "only_word2vec": int((difference == 1).sum()),
        "both_wrong": int((~random_ok & ~word_ok).sum()),
        "accuracy_difference": float(difference.mean()),
        "bootstrap_95": np.percentile(samples, [2.5, 97.5]).tolist()
    }


def main(control=False):
    torch.set_num_threads(1)
    size = len(json.loads((WEIGHTS / "vocab.json").read_text(encoding="utf-8")))
    x, labels = load_split("test")
    y = labels.numpy()
    rows = np.load(CACHE / "test.npz")["line"]
    predictions = {}
    modes = (*MODES, "random_frozen") if control else MODES
    for name in modes:
        model = load_model(name, size)
        history = json.loads((RESULTS / f"{name}_history.json").read_text())
        best = max(history, key=lambda rec: rec["dev_macro_f1"])
        scores = classify(model, x)
        top3 = scores.topk(3, dim=1).indices.numpy()
        pred = top3[:, 0]
        predictions[name] = pred
        report = classification_report(y, pred, labels=list(range(10)),
                                       target_names=LABELS, output_dict=True, zero_division=0)
        summary = {
            "best_epoch": best["epoch"], "dev_macro_f1": best["dev_macro_f1"],
            "n": len(y), "correct": int((pred == y).sum()),
            "accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"],
            "top3": float((top3 == y[:, None]).any(axis=1).mean()),
            "labels": LABELS, "report": report,
            "confusion": confusion_matrix(y, pred, labels=list(range(10))).tolist()
        }
        write_json(name, summary)
        print(name, {k:v for k,v in summary.items() if k not in ('labels','report','confusion')})
    compare = paired_comparison(predictions["random"] == y, predictions["word2vec"] == y)
    print(compare)
    write_json("paired", compare)
    tables = {"predictions.csv": MODES}
    if control:
        tables["predictions_all.csv"] = modes
    for filename, fields in tables.items():
        with (RESULTS / filename).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["test_line", "label", *fields])
            for no, actual, *columns in zip(rows, y, *(predictions[key] for key in fields)):
                writer.writerow([no, LABELS[actual], *(LABELS[j] for j in columns)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true", help="同时评估额外的随机冻结对照组")
    main(parser.parse_args().control)
