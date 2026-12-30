# 用 TextCNN 给中文新闻标题分栏目

“瑞银上调苹果公司评级至买入”在数据里归到科技，两个模型却都选了股票。把“评级”换成未知词，再看预测，Word2Vec 微调组改选了科技，随机组仍选股票。这个例子来自测试文件第 6,164 行。

我们用 THUCNews 十分类标题子集比较两种词向量初始化方式。模型只读标题，每次从财经、房产、股票、教育、科技、社会、时政、体育、游戏、娱乐中选一个栏目。

[演示视频（84 秒，MP4）](demo.mp4) · [项目报告](report.pdf) · [逐条预测](results/predictions_all.csv) · [分类别结果与混淆矩阵](results/word2vec.json)

## 试一条标题

下载项目并解压后，双击 `preview.html` 就能切换 5 条已经预测好的样例，试试遮住不同的词。要输入新标题，在包含 `app.py` 的目录里启动本地服务。推荐 Python 3.12，CPU 即可。初次安装依赖需要联网。

```bash
python -m venv .venv
```

macOS 或 Linux 在终端运行 `source .venv/bin/activate`。Windows 在命令提示符中运行 `.venv\Scripts\activate.bat`。如果 macOS 找不到 python，创建环境的第一条命令改用 python3。

```bash
python -m pip install -r requirements-demo.txt
python app.py
```

在浏览器打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。端口被占用时可以用 `python app.py --port 8766`，地址也改成 8766。按 Ctrl+C 退出。网页只监听本机，运行时不用下载语料。

1. 输入“房贷利率调整，楼市成交回暖”，点“开始分类”。两组都把房产排在第一位。
2. 点“楼市”，程序把这个位置的编号换成 1，保留其他位置不变。两组的第一名都变成财经。页面下方的 3.11% 和 1.21% 仍然是给原栏目“房产”的分数。
3. 恢复原句，再点“成交”，对比两次变化。这个办法能看出模型在这条标题上对哪个位置比较敏感。Softmax 分数不能直接当成答对的概率。

只输入“2026”时，程序会提示补充新闻内容。分词后如果能认出的词只有数字，程序就不会给出栏目。像“2026年高校招生计划公布”这样含有其他已知词的标题可以正常预测。

也可以只看命令行输出。

```bash
python predict.py "中国队加时赛逆转对手晋级决赛"
```

## 实验怎么做

原始语料来自[清华大学 THUCNews](http://thuctc.thunlp.org/)。本项目使用 [649453932 整理的 THUCNews 十分类子集](https://github.com/649453932/Chinese-Text-Classification-Pytorch/tree/master/THUCNews/data)。原始划分是训练 18 万、验证 1 万、测试 1 万，全部是标题。仓库提供权重、词表和下载脚本，原始新闻文件由脚本按需读取。

| 数据 | 原始条数 | 分词、截断和去重后 | 最后送入分类器 |
| --- | ---: | ---: | ---: |
| 训练 | 180,000 | 177,693 | 177,692 |
| 验证 | 10,000 | 9,819 | 9,815 |
| 测试 | 10,000 | 9,775 | 9,769 |

- 统一全半角、英文大小写和数字，用 [jieba](https://pypi.org/project/jieba/0.42.1/) 分词，取前 20 个词。依次处理训练、验证、测试集。相同词序列在同一份数据里遇到不同标签时整组去掉，同标签只留第一条。后面的集合跳过前面见过的词序列。
- 用 177,693 条训练标题建词表和训练 Word2Vec。词频至少为 2，最多保留 40,000 个词，另外用 0 补齐、1 代表未知词。编号后再次排除跨集合重复以及全部是生词的标题。训练集中恰好有 1 条没有留下可识别的词。
- Word2Vec 用 CBOW，维度 64，窗口 4，每次采 5 个负样本，单线程训练 12 轮。两种初始化都把已知词向量归一化，补齐和未知词的初始向量置零。
- TextCNN 分别用 2、3、4 个词的窗口，每种宽度 64 个卷积核。经过 ReLU 和全局最大池化，拼成 192 维，接 Dropout 0.4 和十分类全连接层。
- 表中四组都训练 4 轮，批大小 64，交叉熵损失。卷积层和全连接层用 Adam，学习率 0.002。需要更新词向量时用 SparseAdam，学习率 0.006。随机种子 42，打乱顺序相同。按验证集宏平均 F1 最高的轮次保存权重。

## 在同一批测试标题上比较（分类种子 42）

| 实验 | 初始词向量 | 更新词向量 | 最佳轮次 | 答对条数 | 准确率 | 宏平均 F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| random | 随机 | 是 | 2 | 8,855 | 90.64% | 0.9066 |
| word2vec | Word2Vec | 是 | 2 | 8,842 | 90.51% | 0.9054 |
| frozen | Word2Vec | 否 | 4 | 8,657 | 88.62% | 0.8859 |
| random_frozen（补充） | 随机 | 否 | 4 | 7,288 | 74.60% | 0.7479 |

第一轮验证时，微调组的宏平均 F1 比随机组高约 0.74 个百分点。但测试时，只有随机组答对的有 218 条，只有微调组答对的有 205 条，算下来只差 13 条。把同一条标题的两组对错配对，重采样 2,000 次，微调减随机的准确率差的 95% 区间约为 −0.58 到 +0.29 个百分点，包含 0。这个区间只反映更换测试样本带来的波动。

两组都不更新词向量时，Word2Vec 多判对 1,369 条。再让 Word2Vec 跟着栏目标签一起学，又多判对 185 条。冻结组第 4 轮的验证分数还在升，这个比较只适用于目前的四轮训练。

## 换个训练条件再试

- **换分类训练的随机种子。** 固定数据划分和 Word2Vec 初始矩阵，随机种子分别设为 42、43、44。两组都更新词向量。用 42 时随机组多判对 13 条，换成 43 时微调组多判对 15 条，用 44 时随机组多判对 7 条。三次平均下来，随机组的测试准确率为 90.51%，微调组为 90.49%。[各次测试结果](results/extra/seeds.csv) · [每轮训练及验证记录](results/extra/training.csv)
- **冻结词向量，多练四轮。** 分类种子仍为 42。比较第 4 轮和第 8 轮，随机冻结组的验证集宏 F1 从 74.37% 升到 77.14%，Word2Vec 冻结组从 87.91% 升到 88.22%。[八轮验证记录](results/extra/frozen_dev.csv)
- **只改 Dropout。** 微调组使用种子 42，Dropout 取 0.2、0.4、0.6，四轮中最高的验证集宏 F1 分别是 89.89%、89.88%、89.69%。前两种很接近，原实验仍用 0.4。[逐轮验证结果](results/extra/dropout_dev.csv)

## 复现步骤

已有权重可以直接评估，无需先训练。评估会更新结果，默认训练会覆盖同名模型，建议在独立副本中运行。下列命令使用完整依赖。

```bash
python -m pip install -r requirements.txt
python prepare.py
python evaluate.py --control
python tests.py
```

如果手头有完整的 `cache` 文件夹，可以略过准备步骤。否则 `prepare.py` 从上面的数据源读取并校验四个文件。网络不通时，把同一版本的 `class.txt`、`train.txt`、`dev.txt`、`test.txt` 放在 `data` 下再运行。默认使用随项目保存的初始词向量，脚本会核对词表和矩阵。要自己从训练标题学一遍 Word2Vec，把准备命令换成 `python prepare.py --retrain-vectors`，再执行下列完整训练流程。

```bash
python inspect_vectors.py
python train.py
python train.py --mode random_frozen
python evaluate.py --control
python tests.py
```

`python train.py` 跑三组主实验，下一行是额外的随机冻结组。只跑主实验时用 `python evaluate.py`。网页只展示可更新词向量的两组。重新训练后要重启网页服务才能读取新权重。

### 复跑补充实验

准备好缓存后运行 `python repeat.py`。程序会训练 10 个模型，权重和逐轮日志保存在 `runs/repeat/` 下的各参数目录，汇总表是 `runs/repeat/summary.csv`。重复执行会更新这些目录，随项目提供的 `weights/` 和 `results/` 不变。

先跑三个种子下的两种初始化，在验证集上选好轮次后再算测试集指标。接着跑两个冻结组和两种额外的 Dropout 设置，只查看验证集，汇总表中这四行的测试指标留空。Dropout 为 0.4 的结果复用第一步种子 42 下的微调组。每轮的验证集宏 F1 可以在各参数目录的 `results/*_history.json` 里查到，字段名为 `dev_macro_f1`。

如果只想单独跑一次，可选下面的一条命令。

```bash
python train.py --mode random --seed 43
python train.py --mode frozen --epochs 8
python train.py --mode word2vec --dropout 0.2 --output runs/try
```

三个参数默认分别是种子 42、4 轮和 Dropout 0.4。改动任一参数后，会按参数组合建目录，例如第一条命令写入 `runs/seed43_epochs4_dropout0.4/`。指定 `--output` 可换保存位置，在默认参数下也会另建子目录。`evaluate.py` 从项目根目录的 `weights/` 读取模型。单独运行 `train.py` 时只记录训练和验证分数，三种子下的测试结果需运行 `repeat.py` 复现。

### 运行环境

本次在 macOS、Python 3.12 和 PyTorch 2.9.1 的 CPU 环境上完成。Mac 上用滑动窗口和线性运算实现无填充、步长 1 的卷积，其他平台使用 Conv1d。`tests.py` 用相同输入和参数检查两种写法的输出和梯度，也检查数据划分和逐条预测。没有缓存时只运行推理和卷积相关测试。跨平台重新训练时结果可能略有差异。

使用 Gensim 4.4.0 从头训练词向量时，本机出现过 `our_dot_float` 提示。两次生成的初始矩阵逐字节一致，所有数值均为有限数。默认流程直接读取这份矩阵。换电脑时如需对照报告里的分数，建议先用随附权重评估。

## 查代码和原始结果

| 位置 | 内容 |
| --- | --- |
| `common.py`、`prepare.py` | 分词、编码、去重、数据下载和 Word2Vec |
| `model.py`、`train.py`、`evaluate.py` | 网络、训练、选模、逐条评估与配对重采样 |
| `repeat.py`、`results/extra/` | 三个种子、延长训练和 Dropout 的对照实验与原始记录 |
| `predict.py`、`app.py`、`static/index.html` | 单条预测、遮词和本地页面 |
| `weights/` | 词表、初始矩阵及四组最佳权重 |
| `results/data.json`、`results/nearby.json` | 数据清洗统计、近邻词与余弦相似度 |
| `results/*_history.json`、`results/paired.json` | 每轮训练和验证记录、配对比较 |
| `results/predictions.csv`、`results/predictions_all.csv` | 主实验与含补充实验的预测表。test_line 对应原始 test.txt 行号，从 1 开始 |

方法参考 [Kim 的句子分类卷积网络论文](https://aclanthology.org/D14-1181/) 和 [Mikolov 等人的词向量论文](https://arxiv.org/abs/1301.3781)。数据来源、案例和误判分析见项目报告。
