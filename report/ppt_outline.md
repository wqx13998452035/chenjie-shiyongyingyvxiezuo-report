# PPT 提纲：基于轻量化Transformer的AI生成文本学术诚信检测研究

## 1. 题目页
- 题目：基于轻量化Transformer的AI生成文本学术诚信检测研究
- 作者 万权绪、班级自动化2503、日期 6.12日晚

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
