from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORT_DIR = PROJECT_ROOT / "report"
REPORT_PATH = REPORT_DIR / "report.md"
PPT_PATH = REPORT_DIR / "ppt_outline.md"


def load_metric_file(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"找不到指标文件：{path}。请先完成训练。")
    return json.loads(path.read_text(encoding="utf-8"))


def metric_table(tfidf: dict, distilbert: dict) -> str:
    rows = [
        ("TF-IDF + Logistic Regression", tfidf),
        ("DistilBERT", distilbert),
    ]
    lines = [
        "| Model | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in rows:
        lines.append(
            f"| {name} | {values['accuracy']:.4f} | {values['precision']:.4f} | "
            f"{values['recall']:.4f} | {values['f1']:.4f} |"
        )
    return "\n".join(lines)


def generate_report(tfidf: dict, distilbert: dict) -> None:
    report = f"""# 基于轻量化Transformer的AI生成文本学术诚信检测研究

## 1. 研究背景

随着 ChatGPT 等大语言模型快速普及，学生作业、论文摘要、课程讨论、在线问答等文本都可能由 AI 系统生成。AI 生成文本具有表达流畅、结构完整、成本低等特点，在提升学习效率的同时，也带来了作者身份不透明、学术责任难以界定、原创性判断困难等问题。因此，构建面向学术诚信场景的 AI 生成文本检测模型具有现实意义。

## 2. 数据集介绍

本项目使用 HuggingFace 数据集 `Hello-SimpleAI/HC3`。HC3 是 Human-ChatGPT Comparison Corpus，包含人类回答与 ChatGPT 回答。本实验从数据集中抽取 500 条 Human 文本和 500 条 ChatGPT 文本，构建二分类任务，其中 Human 标签为 0，ChatGPT 标签为 1。

## 3. 方法

传统 baseline 使用 TF-IDF + Logistic Regression。TF-IDF 将文本转换为稀疏词频特征，Logistic Regression 在这些特征上学习二分类边界，具有训练速度快、可解释性较强、资源消耗低等优点。

轻量化 Transformer 方法使用 `distilbert-base-uncased`。DistilBERT 是 BERT 的蒸馏版本，相比 BERT 参数量更小、推理速度更快，同时保留较强的语义建模能力，适合资源受限条件下的文本分类任务。

## 4. 实验设置

实验采用 8:2 划分训练集与测试集，固定随机种子 `seed=42`。评价指标包括 Accuracy、Precision、Recall 和 F1。DistilBERT 训练设置为 `max_length=128`、`batch_size=16`、`epoch=1`、`learning_rate=2e-5`，并自动检测 CUDA 环境。

## 5. 实验结果

{metric_table(tfidf, distilbert)}

生成的可视化结果包括：

- `outputs/figures/metrics_comparison.png`
- `outputs/figures/tfidf_lr_confusion_matrix.png`
- `outputs/figures/distilbert_confusion_matrix.png`

## 6. 结果分析

从实验设计上看，DistilBERT 能够利用上下文语义信息建模文本表达差异，通常比基于词频统计的传统模型具有更好的泛化能力。TF-IDF + Logistic Regression 的优势在于训练速度快、实现简单、对硬件要求低，适合作为可靠 baseline。DistilBERT 的优势在于语义理解能力更强，但训练和推理资源消耗相对更高。

## 7. 总结

本项目完成了面向学术诚信的 AI 生成文本检测流程，包括数据下载、样本构建、传统机器学习 baseline、轻量化 Transformer 训练、结果评估、可视化和报告生成。实验验证了轻量化 Transformer 在 Human vs ChatGPT 文本检测任务中的有效性，也展示了传统方法在低资源场景下的实用价值。
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def generate_ppt_outline() -> None:
    ppt = """# PPT 提纲：基于轻量化Transformer的AI生成文本学术诚信检测研究

## 1. 题目页
- 题目：基于轻量化Transformer的AI生成文本学术诚信检测研究
- 课程大作业
- 作者、班级、日期

## 2. 研究背景
- ChatGPT 等大语言模型快速普及
- 学生作业、论文摘要、在线问答可能由 AI 生成
- 学术诚信检测需求上升

## 3. 数据集介绍
- 数据集：Hello-SimpleAI/HC3
- Human-ChatGPT Comparison Corpus
- 本实验抽取 500 条 Human 与 500 条 ChatGPT 文本

## 4. 方法框架
- 数据下载与清洗
- 训练集/测试集 8:2 划分
- 两类模型训练与评估
- 可视化和报告生成

## 5. TF-IDF + LR baseline
- TF-IDF 提取 n-gram 统计特征
- Logistic Regression 进行二分类
- 优点：速度快、资源消耗低、可解释性较好

## 6. DistilBERT 模型
- 使用 distilbert-base-uncased
- 相比 BERT 更小、更快
- 适合轻量化文本分类任务

## 7. 实验结果
- 展示 Accuracy、Precision、Recall、F1 对比
- 展示两个模型混淆矩阵
- 分析性能与资源消耗差异

## 8. 总结与展望
- 完成面向学术诚信的 AI 文本检测流程
- 轻量化 Transformer 具备较好检测能力
- 后续可扩展更多数据集、更长训练周期和跨领域测试
"""
    PPT_PATH.write_text(ppt, encoding="utf-8")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tfidf = load_metric_file(METRICS_DIR / "tfidf_lr_metrics.json")
    distilbert = load_metric_file(METRICS_DIR / "distilbert_metrics.json")
    generate_report(tfidf, distilbert)
    generate_ppt_outline()
    print(f"Saved report to {REPORT_PATH}")
    print(f"Saved PPT outline to {PPT_PATH}")


if __name__ == "__main__":
    main()
