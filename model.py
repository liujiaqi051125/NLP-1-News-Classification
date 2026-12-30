"""用三个宽度的一维卷积提取连续词组特征。"""
import sys

import torch
from torch import nn
from torch.nn import functional as F

from common import WEIGHTS, LABELS, PAD, DIM


def convolve(x, conv):
    # Mac CPU 上直接展开滑动窗口，和无填充、步长为 1 的 Conv1d 等价。
    # 其他平台直接调用 PyTorch 卷积，tests.py 中用相同权重比较两种结果。
    if sys.platform == "darwin" and x.device.type == "cpu":
        return window_conv(x, conv)
    return conv(x.transpose(1, 2)).transpose(1, 2)


def window_conv(x, conv):
    k = conv.kernel_size[0]
    frames = x.unfold(1, k, 1).transpose(2, 3).flatten(2)
    filters = conv.weight.transpose(1, 2).flatten(1)
    return F.linear(frames, filters, conv.bias)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, DIM, padding_idx=PAD, sparse=True)
        self.convs = nn.ModuleList([nn.Conv1d(DIM, 64, k) for k in (2, 3, 4)])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(3 * 64, len(LABELS))

    def forward(self, ids):
        x = self.embedding(ids)
        pooled = []
        for conv in self.convs:
            h = convolve(x, conv)
            pooled.append(F.relu(h).amax(dim=1))
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


def load_model(name, size, weights=WEIGHTS):
    state = torch.load(weights / f"{name}.pt", map_location="cpu", weights_only=True)
    model = TextCNN(size)
    model.load_state_dict(state)
    return model.eval()
