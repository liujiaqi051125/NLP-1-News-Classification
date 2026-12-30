"""python tests.py 在无语料时检查推理和卷积。有 cache 时另检查数据和训练结果。"""
import csv
import json
import unittest
from itertools import combinations

import numpy as np
import torch

from common import CACHE, RESULTS, WEIGHTS, ROOT, DIM, MAX_LEN, LABELS, encode, tokenize
from model import load_model, window_conv
from predict import Predictor


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.predictor = Predictor()

    def test_tokenize_and_pad(self):
        self.assertEqual(tokenize("ＡＩ，３.５亿元！")[:2], ["ai", "<NUM>"])
        self.assertEqual(encode(["a", "b"], {"a": 2}), [2, 1] + [0] * (MAX_LEN - 2))
        self.assertEqual(len(encode(["a"] * 22, {"a": 2})), MAX_LEN)

    def test_bad_inputs(self):
        for text in [None, "", "  ", "！！！", "甲" * 81, "abcxyzqqq"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.predictor.predict(text)

    def test_numbers_need_context(self):
        for text in ("2026", "２０２６，３.５", "abcxyzqqq 2026"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "补充"):
                self.predictor.predict(text)
        result = self.predictor.predict("2026年高校招生计划公布")
        self.assertIn("<NUM>", result["tokens"])
        self.assertEqual(set(result["models"]), {"random", "word2vec"})

    def test_mask_keeps_the_score_of_the_original_top_class(self):
        result = self.predictor.predict("房贷利率调整，楼市成交回暖")
        index = result["tokens"].index("楼市")
        ids = encode(result["tokens"], self.predictor.vocab)
        ids[index] = 1
        with torch.inference_mode():
            for name, model in self.predictor.models.items():
                info = result["models"][name]
                self.assertEqual(info["top"][0]["label"], "房产")
                masked = info["masked"][index]
                self.assertEqual(masked["label"], "财经")
                score = model(torch.tensor([ids])).softmax(1)[0, LABELS.index("房产")]
                self.assertAlmostEqual(masked["score"], score.item(), places=5)

    def test_convolution(self):
        # 同一批输入、卷积核和上游梯度，分别核对输出、输入梯度和参数梯度。
        torch.manual_seed(42)
        x = torch.randn(5, MAX_LEN, DIM, requires_grad=True)
        for conv in self.predictor.models["random"].convs:
            a = window_conv(x, conv)
            b = conv(x.transpose(1, 2)).transpose(1, 2)
            grad = torch.randn_like(a)
            args = (x, conv.weight, conv.bias)
            ga = torch.autograd.grad(a, args, grad)
            gb = torch.autograd.grad(b, args, grad)
            print("窗口", conv.kernel_size[0], "前向最大绝对误差", (a - b).detach().abs().max().item())
            for v, w in zip((a, *ga), (b, *gb)):
                torch.testing.assert_close(v, w, rtol=1e-4, atol=3e-5)

    def test_checkpoints(self):
        size = len(self.predictor.vocab)
        for name in ("random", "word2vec", "frozen", "random_frozen"):
            m = load_model(name, size)
            self.assertEqual(int(m.embedding.weight[0].count_nonzero()), 0)
            self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))


@unittest.skipUnless((CACHE / "test.npz").exists(), "先运行 python prepare.py 以检查数据")
class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.vocab = read(WEIGHTS / "vocab.json")

    def test_splits(self):
        stats = read(RESULTS / "data.json")
        unique = {}
        for name in ("train", "dev", "test"):
            with np.load(CACHE / f"{name}.npz") as data:
                x, y = data["x"], data["y"]
                self.assertEqual(x.shape, (stats[name]["used"], MAX_LEN))
                self.assertTrue((x.max(axis=1) >= 2).all())
                self.assertTrue(0 <= x.min() and x.max() < len(self.vocab))
                self.assertEqual(dict(zip(LABELS, np.bincount(y).tolist())), stats[name]["by_label"])
                self.assertEqual(len(np.unique(data["line"])), len(y))
                unique[name] = {row.tobytes() for row in x}
        for a, b in combinations(unique, 2):
            self.assertTrue(unique[a].isdisjoint(unique[b]), (a, b))

    def test_initialization(self):
        from train import create_model
        a = create_model("random")
        for mode in ("random", "word2vec", "frozen", "random_frozen"):
            b = create_model(mode)
            self.assertEqual(b.embedding.weight.requires_grad, mode in ("random", "word2vec"))
            for key, params in b.named_parameters():
                if not key.startswith("embedding"):
                    self.assertTrue(torch.equal(params, a.state_dict()[key]))
        for initial, frozen in (("random", "random_frozen"), ("word2vec", "frozen")):
            before = create_model(initial).embedding.weight
            after = load_model(frozen, len(self.vocab)).embedding.weight
            torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)

    def test_experiment_settings(self):
        from train import create_model, run_path
        self.assertEqual(run_path(42, 4, 0.4), ROOT)
        paths = {run_path(43, 4, 0.4), run_path(42, 8, 0.4), run_path(42, 4, 0.2),
                 run_path(42, 4, 0.4, ROOT / "runs")}
        self.assertEqual(len(paths), 4)
        self.assertTrue(all(p.parent == ROOT / "runs" for p in paths))
        a = create_model("word2vec", seed=42)
        b = create_model("word2vec", seed=43, dropout=0.2)
        self.assertEqual(b.dropout.p, 0.2)
        self.assertTrue(torch.equal(a.embedding.weight, b.embedding.weight))
        self.assertFalse(torch.equal(a.fc.weight, b.fc.weight))

    def test_scores(self):
        from sklearn.metrics import f1_score
        from train import classify, load_split
        x, y = load_split("test")
        with (RESULTS / "predictions_all.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        self.assertEqual([r["label"] for r in records], [LABELS[i] for i in y.tolist()])
        for name in ("random", "word2vec", "frozen", "random_frozen"):
            pred = classify(load_model(name, len(self.vocab)), x).argmax(1)
            summary = read(RESULTS / f"{name}.json")
            history = read(RESULTS / f"{name}_history.json")
            self.assertEqual(summary["best_epoch"], max(history, key=lambda t: t["dev_macro_f1"])["epoch"])
            self.assertEqual(summary["correct"], int((pred == y).sum()))
            self.assertAlmostEqual(summary["macro_f1"], f1_score(y.numpy(), pred.numpy(), average="macro"))
            self.assertEqual([r[name] for r in records], [LABELS[i] for i in pred.tolist()])


if __name__ == "__main__":
    unittest.main(verbosity=2)
