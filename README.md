# 基于轻量化Transformer的AI生成文本学术诚信检测研究

本项目使用 HuggingFace 数据集 `Hello-SimpleAI/HC3` 构建 Human vs ChatGPT 二分类任务，用于模拟学生作业、论文摘要、在线问答等场景中的 AI 生成文本检测。

项目包含两种方法对比：

- 传统机器学习 baseline：TF-IDF + Logistic Regression
- 轻量化 Transformer：DistilBERT 二分类模型

## 环境安装

建议使用 Python 3.9 或以上版本。

```bash
cd academic_integrity_detector
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell 可使用：

```powershell
cd academic_integrity_detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 一键运行

```bash
python run_all.py
```

项目默认使用国内常用 HuggingFace 镜像(笔者的wsl环境没配置好环境变量 笔者是个大懒人：

```bash
HF_ENDPOINT=https://hf-mirror.com
```

代码会自动设置这个端点，通常不需要额外配置代理。如果想手动指定其他镜像，可以在运行前覆盖：

```bash
export HF_ENDPOINT=https://hf-mirror.com
python run_all.py
```

程序默认会清理 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` 等代理环境变量，避免 WSL 中残留的 SOCKS 代理影响镜像下载。如果确实需要使用系统代理，可以这样运行：

```bash
USE_SYSTEM_PROXY=1 python run_all.py
```

运行后会自动完成：

1. 下载并抽样 HC3 数据集
2. 训练 TF-IDF + Logistic Regression
3. 训练 DistilBERT
4. 生成指标图和混淆矩阵
5. 生成课程报告和 PPT 提纲

## 输出文件说明

- `outputs/hc3_sample.csv`：1000 条样本，字段为 `text,label`
- `outputs/models/tfidf_lr.joblib`：TF-IDF + LR 模型
- `outputs/models/distilbert/`：DistilBERT 模型与 tokenizer
- `outputs/metrics/tfidf_lr_metrics.json`：TF-IDF + LR 指标
- `outputs/metrics/distilbert_metrics.json`：DistilBERT 指标
- `outputs/figures/metrics_comparison.png`：两个模型指标对比柱状图
- `outputs/figures/tfidf_lr_confusion_matrix.png`：TF-IDF + LR 混淆矩阵
- `outputs/figures/distilbert_confusion_matrix.png`：DistilBERT 混淆矩阵
- `report/report.md`：自动生成的课程报告
- `report/ppt_outline.md`：8 页 PPT 提纲

## 单独运行模块

```bash
python -m src.prepare_data
python -m src.train_tfidf_lr
python -m src.train_distilbert
python -m src.visualize
python -m src.evaluate
```

如果数据集或预训练模型无法下载，请检查网络连接，或提前配置 HuggingFace 镜像与缓存目录。
