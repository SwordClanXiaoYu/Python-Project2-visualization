# 鸢尾花分类可视化

[English](README.md) · [实验结果与图件](SUMMARY.md)

这是 Python 程序设计课程的项目 2。我用 Matplotlib 对比逻辑回归和随机森林的预测，再观察一个三维决策平面在训练中如何移动、哪些样本因此改变了预测类别。

![三维决策平面与 virginica 的预测概率](outputs/report/spatial_pair.png)

## 实现内容

1. **任务 1：对比两种分类器。** 用花瓣长和宽预测三个物种。两种模型用同一批样本训练和验证。图中分别显示预测类别和各物种的概率。
2. **任务 2–3：绘制三维决策平面与概率图。** 加入花萼宽，只保留两个物种。用拟合后的参数求出 $P(\mathrm{virginica})=0.5$ 的平面，再在规则网格上查询预测概率。
3. **任务 4：观察训练中的平面变化。** 另训一个二分类模型，记录 200 轮。每轮计算平面的朝向和有向偏移，并检查哪些样本改变了预测类别。

## 实现分工

课程提供 [`main.py`](main.py)，负责读取数据、划分样本、拟合基本模型和调用绘图函数。本项目补全了 [`tasks.py`](tasks.py) 的四个绘图函数，并加入采样对照、报告组合图和训练扩展。任务 4 重新训练模型，不回放课件提供的状态。

## 运行方法

下面的命令已在 Python 3.12 下验证。请在项目根目录运行，建议使用虚拟环境：

```bash
python -m pip install -r requirements.txt
python main.py --completed --out check-outputs
python report_figures.py
python task4_kinematics.py
```

`main.py` 在 `check-outputs/` 生成六张 PNG。加上 `--completed` 后，如果某个必做绘图函数未实现，程序会以错误状态退出。后两个命令在 `outputs/` 重建图件和数值结果；三个脚本都支持 `--out PATH` 指定其他目录。代码直接读取 [scikit-learn 内置的 Iris 数据集](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)，不需要另下载数据或课件。

## 测试结果

二维实验按物种分层，取 105 个样本训练、45 个样本验证，随机种子为 42。

| 模型 | 验证集判对数 | 准确率 |
| --- | ---: | ---: |
| 逻辑回归 | 41/45 | 91.1% |
| 随机森林 | 43/45 | 95.6% |

三维模型和任务 4 各自用两个物种的全部 100 个样本拟合，不报告验证准确率。任务 4 中，4 个样本各改判一次。第 50 轮已完成首末轮损失总降幅的 97.9%，最后一次改判发生在第 121 轮。

## 仓库说明

| 文件 | 用途 |
| --- | --- |
| [`report_figures.py`](report_figures.py)、[`report_panels.py`](report_panels.py) | 绘制主图、报告组合图和采样对照图。 |
| [`task4_kinematics.py`](task4_kinematics.py)、[`task4_story.py`](task4_story.py) | 训练扩展模型，绘制平面轨迹与样本改判。 |
| [`outputs/vector/`](outputs/vector/) · [`outputs/report/`](outputs/report/) · [`outputs/comparisons/`](outputs/comparisons/) | 六张主图的 PDF、报告组合图和采样对照图。 |
| [`outputs/task4/`](outputs/task4/) | 训练扩展的 PNG 和 PDF 图件。 |
| [`figure_data.json`](outputs/figure_data.json) · [`plane_trace.csv`](outputs/task4/plane_trace.csv) · [`prediction_switches.csv`](outputs/task4/prediction_switches.csv) | 验证结果、逐轮测量和改判记录。 |
| [`SUMMARY.md`](SUMMARY.md) | 读图说明、采样检验和实验细节。 |

仓库未收录课程课件、可选回放数据和实验报告。前一个课程项目：[用 NumPy 实现 ViT 图像编码器](https://github.com/SwordClanXiaoYu/-Python-Project1-numpy-image-encoder)。

## AI 辅助说明

Codex 协助编写和检查绘图、复现代码，并整理文档；Gemini 协助润色实验报告。实验数值由项目脚本运行得到。
