# 含 Emoji 的中文垃圾文本检测

面向含 Emoji、同音字和形近字的中文短文本，构建从字符特征提取到垃圾文本二分类的 Python 实验工程。项目结合汉字字音字形相似度和 Emoji 释义向量，比较不同字符表示在同类分类器下的表现。

## 我的贡献

- 主做汉字字音字形编码与相似度建模。结合拼音、四角编码、结构和笔画数构造特征，按字音或字形相似度召回近邻字符，并按字符频次加权聚合向量。
- 主做字符特征融合、句向量构造和分类评估。整合汉字与 Emoji 向量，对训练样本过采样，使用线性核 SVM 分类，并用混淆矩阵和各类别的 F1 分析结果。
- 与队友共同整理 Emoji 中文释义并训练表示向量。使用 SentenceTransformer 编码释义，通过 PyTorch 学习 Emoji ID 的嵌入并导出向量。

## 实现流程

1. 使用 NFKC 规范化输入，清理噪声并保留汉字和 Emoji。
2. 基于字音和字形计算字符相似度，取两者较高值，聚合相似字符的初始向量。实验涵盖 Word2Vec 和字符级 SentenceTransformer 两种初始表示。
3. 对汉字和 Emoji 向量分别做 L2 归一化，合并向量表，再按字符间点积构造句子表示。
4. 划分训练集和测试集，仅对训练集做随机过采样。训练线性核 SVM，输出混淆矩阵及分类报告。

## 实验记录

以下为本科团队项目归档结果。两组 SVM 结果各包含 8,141 个测试样本，其中普通文本 2,580 条、垃圾文本 5,561 条。准确率和 F1 以原报告的两位小数列出。

| 字符表示与分类器 | 准确率 | 宏平均 F1 | 加权 F1 | 普通文本 F1 |
| --- | ---: | ---: | ---: | ---: |
| Word2Vec + 线性核 SVM | 0.95 | 0.94 | 0.95 | 0.92 |
| 字符级 SentenceTransformer + 线性核 SVM | 0.91 | 0.90 | 0.91 | 0.86 |

当前 `main.py` 默认走字符级 SentenceTransformer 路径。归档流程在训练、测试划分之前构建语料特征，表中分数对应当时的离线实验设置。评估实际使用句向量，脚本中另外构造的长串特征尚未接入分类输入。

## 源码与运行

| 文件 | 用途 |
| --- | --- |
| [`main.py`](main.py) | 文本清洗、字符与句向量构造、分类训练和评估 |
| [`utils.py`](utils.py)、[`ssc_similarity.py`](ssc_similarity.py)、[`four_corner_method/`](four_corner_method/) | 字音字形编码、相似度和字典读取 |
| [`data_crawl.py`](data_crawl.py) | 解析本地保存的 Emoji 页面快照，提取结构化释义 |
| [`emoji_embedding.py`](emoji_embedding.py) | 训练 Emoji 向量并导出 NPZ |
| [`emoji_embedding_pre.py`](emoji_embedding_pre.py)、[`emoji_embedding_test.py`](emoji_embedding_test.py) | Emoji 表示的历史实现和直接编码对照 |
| [`test.py`](test.py) | 查看 PyTorch 版本和 CUDA 可用性 |

克隆后在仓库根目录运行以下示例。它使用合成编码检查字音与字形的匹配规则，只需 Python 标准环境。

```bash
python -c "from ssc_similarity import computeSSCSimilarity as score; print(round(score('12345678901', '12340000000'), 2), round(score('12345678901', 'AAAAAAAAAAA'), 2))"
```

预期输出为 `1.0 0.0`。

完整训练需要自行准备带标签的中文文本、停用词和汉字编码字典，以及 Emoji 中文释义。`main.py` 读取 `data/dataset.txt`，每行是以制表符分隔的标签和文本。它还依赖 `data/hit_stopwords.txt`、`data/hanzijiegou_2w.txt`、`data/chinese_unicode_table.txt`、`four_corner_method/data/data.pkl` 和 `data/emoji.txt`，以及 `paraphrase-multilingual-MiniLM-L12-v2` 模型。Python 依赖以 [`requirements.txt`](requirements.txt) 为起点，另需安装 `regex`。完整训练和历史指标尚未在本仓库的公开版本中重新运行。

`data_crawl.py` 保留了归档中的 HTML 解析流程。运行此辅助脚本前，请提供本地页面快照，并将读取编码设为与快照一致的有效编码，例如 UTF-8。

## 项目来源

本仓库是 2025 年 6 月本科团队项目的个人作品集版本。项目介绍依据归档源码及团队实验记录整理。
