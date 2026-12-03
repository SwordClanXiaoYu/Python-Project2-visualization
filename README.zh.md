# 项目 2 · 鸢尾花分类可视化

[English](README.md) · [详细实验结果](SUMMARY.md)

Python 程序设计课程项目：比较逻辑回归和随机森林在 Iris 数据上的预测，绘制三特征逻辑回归的决策平面，并追踪训练中平面如何运动、哪些样本因此改变预测类别。

![三特征空间中的决策平面与 virginica 预测概率](outputs/report/spatial_pair.png)

## 主要结果

| 分析 | 结果 |
| --- | --- |
| 二维三分类 | 同一留出验证集上，逻辑回归判对 41/45（91.1%），随机森林判对 43/45（95.6%）。 |
| 三维二分类 | 直接求出 `P(virginica) = 0.5` 的解析决策平面；规则网格展示平面之外的概率变化。 |
| 训练扩展 | 4 个训练样本曾改判。第 50 轮已完成首末轮损失总降幅的 97.9%，最后一次改判在第 121 轮。 |

二维结果来自留出验证集；三维二分类在选出的 100 个样本上拟合，训练扩展则在同一批样本上另行训练。因此，后两者不提供额外的验证准确率。

[决策区域](outputs/report/regions_by_model.png) · [分类概率](outputs/report/probabilities_by_model.png) · [边界运动](outputs/task4/boundary_in_motion.png) · [平面运动学](outputs/task4/plane_kinematics.png)

## 本地复现

已用 Python 3.12 验证。建议先进入虚拟环境，再在项目根目录运行：

```bash
python -m pip install -r requirements.txt
python main.py --completed --out check-outputs
python report_figures.py
python task4_kinematics.py
```

- `main.py` 检查四个必做绘图函数，生成六张 PNG。使用 `--completed` 时，任何尚未实现的必做调用都会使检查失败。
- `report_figures.py` 生成主图、报告组合图、采样对照（PNG/PDF）和 `outputs/figure_data.json`。
- `task4_kinematics.py` 生成训练扩展图，并在 `outputs/task4/` 写入逐轮参数与样本改判记录（CSV）。

仓库附有可直接查看的结果。三个脚本均支持 `--out PATH` 指定其他输出目录。数据来自 [scikit-learn 内置 Iris 数据集](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)，不必另下载数据或课件。

## 来源与实现分工

[`main.py`](main.py) 是课程提供的数据与模型入口。本项目实现了 [`tasks.py`](tasks.py) 中的四个绘图函数、[`report_figures.py`](report_figures.py) 和 [`report_panels.py`](report_panels.py) 中的对比分析与组合图，以及 [`task4_kinematics.py`](task4_kinematics.py) 和 [`task4_story.py`](task4_story.py) 中的独立训练扩展。任务 4 不回放课程提供的训练状态；课件和可选回放文件不随本仓库分发。
