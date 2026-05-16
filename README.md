# vertical-fl-logistic-demo

A lightweight teaching project for understanding the basic workflow of **vertical federated learning** with logistic regression.

This repository simulates a two-party vertical federated learning setting. Party A and Party B hold different feature columns of the same samples. Party A holds the labels. The project shows how the parties can jointly train a simple logistic regression model without directly merging raw feature tables.

## 1. 项目简介

`vertical-fl-logistic-demo` 是一个面向纵向联邦学习原理教学的轻量级实验工程。项目使用合成二分类数据，将特征按列切分到两个参与方，模拟多方在样本对齐后联合训练逻辑回归模型的过程。

项目重点不是实现生产级隐私计算系统，而是帮助学生理解以下问题：

- 什么是纵向联邦学习；
- 为什么参与方持有的是同一样本的不同特征；
- 标签方和非标签方在训练中的角色差异；
- 中间结果、残差和梯度如何支撑联合训练；
- 联合建模相比单方建模可能带来的效果提升。

## 2. 教学目标

完成本实验后，学生应能够理解：

1. 纵向联邦学习的基本数据组织方式；
2. Party A、Party B 与 Coordinator 的基本职责；
3. 逻辑回归在特征分布式场景下的训练流程；
4. 本地特征贡献值、全局 logit、预测概率和残差之间的关系；
5. 教学模拟与真实隐私保护系统之间的区别。

## 3. 工程结构

```text
vertical-fl-logistic-demo/
├── README.md
├── requirements.txt
├── config.py
├── data_split.py
├── party_a.py
├── party_b.py
├── coordinator.py
├── metrics.py
├── train_vfl.py
├── results/
│   └── .gitkeep
└── .gitignore
```

## 4. 快速开始

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

Run the vertical federated learning demo:

```bash
python train_vfl.py
```

The training log will be printed in the terminal. A CSV training history and a loss curve will be saved under `results/`.

## 5. 实验流程

本项目采用如下流程：

1. 生成一个二分类合成数据集；
2. 将样本特征按列划分给 Party A 和 Party B；
3. Party A 持有标签，Party B 不持有标签；
4. 两方分别计算本地线性输出；
5. Coordinator 聚合两方输出，得到全局预测概率；
6. Party A 根据标签计算残差；
7. 两方基于残差分别更新本地模型参数；
8. 每轮训练后评估联合模型效果。

## 6. 核心原理

逻辑回归的预测形式为：

```text
p = sigmoid(Xw + b)
```

在纵向联邦学习中，特征被拆分为两部分：

```text
X = [X_A, X_B]
w = [w_A, w_B]
```

因此全局线性输出可以拆分为：

```text
z = X_A w_A + X_B w_B + b
```

Party A 只计算 `X_A w_A`，Party B 只计算 `X_B w_B`。Coordinator 或标签方将两方中间结果组合后计算预测概率，再根据标签得到残差：

```text
residual = sigmoid(z) - y
```

随后，两方分别使用同一个残差更新自己的本地参数：

```text
grad_A = X_A^T residual / n
grad_B = X_B^T residual / n
```

这个过程体现了纵向联邦学习中的基本思想：各方不直接合并原始特征，但可以围绕模型训练交换必要的中间结果。

## 7. 适用范围与说明

本项目适用于本科生、研究生在学习联邦学习和隐私计算基本原理时进行动手实验。项目代码尽量保持简洁，便于阅读和修改。

需要注意：

- 本项目仅为教学模拟；
- 项目没有实现真实样本对齐协议；
- 项目没有实现同态加密、安全多方计算或可信执行环境；
- 项目中的 Coordinator 可以看到教学所需的中间结果；
- 项目不适合作为生产级纵向联邦学习系统使用。

## 8. 项目声明

**Project Name:** vertical-fl-logistic-demo  
**Project Authors:** Zhi Li, Tianxin Liu, Bingbin Ye  
**Affiliation:** College of Cyber Security, Jinan University  
**作者单位：** 暨南大学网络空间安全学院

This project is developed as a lightweight teaching and hands-on learning tool for understanding the basic workflow of vertical federated logistic regression in federated learning. It is intended for undergraduate and graduate students to conduct simple verification experiments on vertical federated learning principles.
