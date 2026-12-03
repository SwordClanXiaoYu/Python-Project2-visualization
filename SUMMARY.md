# 鸢尾花分类：实验结果与图件

本文记录模型结果、图件和采样检验。运行命令见 [README](README.zh.md)；完整数值见 [`figure_data.json`](outputs/figure_data.json)。

## 1. 二维分类与预测概率（任务 1）

### 数据和验证结果

Iris 一共有 150 个样本，三个物种各 50 个。二维实验只用花瓣长 $x_3$ 和花瓣宽 $x_4$，单位为 cm。程序按物种分层抽样，每类取 35 个训练样本和 15 个验证样本，随机种子为 42。两种模型使用同一划分；程序只用训练集计算标准化参数。随机森林包含 100 棵树，随机种子也是 42。

| 模型 | 验证集判对数 | 准确率 | setosa → 其他 | versicolor → virginica | virginica → versicolor |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归 | 41/45 | 91.1% | 0 | 1 | 3 |
| 随机森林 | 43/45 | 95.6% | 0 | 1 | 1 |

箭头从真实物种指向预测物种。两个模型都判对了验证集中的 15 个 *setosa* 样本。它们只在 2 个验证样本上给出不同预测，这两次都是随机森林判对。这是单次划分的结果，不能据此断定随机森林在其他划分上也更好。

### 决策区域（图 1、2）

| 图 1 · 逻辑回归 | 图 2 · 随机森林 |
| :---: | :---: |
| ![逻辑回归的决策区域](outputs/logistic_regions.png) | ![随机森林的决策区域](outputs/forest_regions.png) |
| [PDF](outputs/vector/logistic_regions.pdf) | [PDF](outputs/vector/forest_regions.pdf) |

散点标出 150 个实测样本的真实物种。底色表示模型在该处预测概率最高的物种，不表示样本密度。逻辑回归的决策边界是直线；图上的细小锯齿来自取样。随机森林按单个特征的阈值切分，因此图中有水平和竖直的边缘。

有一个验证样本的花瓣长为 4.5 cm、宽为 1.7 cm，真实物种是 *virginica*。两种模型都误判为 *versicolor*，给该类别的概率分别为 0.573 和 0.821。

### 三个物种的预测概率（图 3、4）

程序在 $160\times120$ 个网格点上查询模型，再按概率区间填色，每档宽 0.1。每行从左到右依次为 *setosa*、*versicolor* 和 *virginica*，共用 0–1 色标。紫色表示低值，黄色表示高值。

![图 3：逻辑回归的分类概率](outputs/logistic_probabilities.png)

逻辑回归的概率连续变化。图中的色带来自分档，弯曲的边缘是等概率线，并非拟合出来的椭圆。[图 3 PDF](outputs/vector/logistic_probabilities.pdf)

![图 4：随机森林的分类概率](outputs/forest_probabilities.png)

随机森林的预测在树的阈值处可以跳变。图中个别细色带来自网格间的插值，不能据此认为模型在该处连续变化。第 4 节的逐格图不做这种插值。[图 4 PDF](outputs/vector/forest_probabilities.pdf)

空心方框 $A=(5.0,1.2)$ cm 是课件给定的探测点，没有真实标签。下表是模型在该坐标的直接输出，不是从图上读出的近似值。

| 模型 | P(setosa) | P(versicolor) | P(virginica) | 预测物种 |
| --- | ---: | ---: | ---: | --- |
| 逻辑回归 | 0.013 | 0.847 | 0.140 | versicolor |
| 随机森林 | 0.000 | 0.380 | 0.620 | virginica |

## 2. 三维决策平面（任务 2）

三维实验去掉 *setosa*，加入花萼宽 $x_2$。二分类逻辑回归用 *versicolor* 和 *virginica* 的全部 100 个样本拟合。输入是原始厘米值，不沿用二维实验的标准化参数，也不另设验证集。

![图 5：三维决策平面和实测样本](outputs/boundary_3d.png)

灰色平面上，两个物种的预测概率都是 0.5。白色菱形标出一个计算得到的交点，不是实测样本。[图 5 PDF](outputs/vector/boundary_3d.pdf)

令 $q=P(\mathrm{virginica}\mid x)$，拟合模型的得分和概率为：

$$
s=-0.606888x_2+2.794962x_3+2.437415x_4-15.980358,\qquad q=\frac{1}{1+e^{-s}}.
$$

上式系数取六位小数。程序用未舍入的系数令 $s=0$，给定 $x_2,x_4$ 的范围端点后求 $x_3$，得到平面的四个顶点。把这四个顶点代回模型，$q$ 均为 0.5，数值容差为 $10^{-12}$。

固定 $x_2=3.0$ cm、$x_3=5.0$ cm，只改变花瓣宽：

| 花瓣宽 $x_4$（cm） | 得分 $s$ | $q$ | 位置 |
| ---: | ---: | ---: | --- |
| 1.20000 | −0.9013 | 0.2888 | versicolor 一侧 |
| 1.56978 | ≈ 0 | 0.5000 | 决策平面上（白色菱形） |
| 1.90000 | +0.8049 | 0.6910 | virginica 一侧 |

## 3. 三维预测概率（任务 3）

![图 6：三维网格上的预测概率](outputs/probability_3d.png)

图 6 沿用图 5 的模型、坐标范围和视角。小方点是网格探测点，颜色表示 $q$；有描边的大符号是实测样本，颜色和形状表示物种。三个网格轴的取值范围分别为 2.0–3.8、3.0–6.9 和 1.0–2.5 cm。网格点不代表实际观测到的花。[图 6 PDF](outputs/vector/probability_3d.pdf)

图 5 画出类别切换的位置，图 6 显示两侧的概率。预测类别在 $q=0.5$ 处切换，$q$ 本身连续变化。实测点与平面在二维投影中重叠，也不等于它在分界上；可以把该点的三维坐标代入模型检查。

## 4. 采样和视角对照

### 二维决策区域的采样误差

![两种模型在三档二维网格上的决策区域](outputs/comparisons/sampling_2d.png)

模型和绘图范围保持不变：花瓣长取 0.6–7.3 cm，花瓣宽取 −0.1–2.8 cm。负值只用于给图留边。程序用最近的采样点给背景着色，再在另一组 $480\times360$ 个格子中心直接查询模型，统计网格填色的类别与模型直接输出的类别有多少不一致。这里比较的是绘图近似，不是验证错误率。

| 采样网格 | 点数 | 逻辑回归不一致率 | 随机森林不一致率 |
| --- | ---: | ---: | ---: |
| 4 × 3 | 12 | 19.32% | 28.49% |
| 13 × 9 | 117 | 5.19% | 6.40% |
| 160 × 120 | 19,200 | 0.38% | 0.61% |

主图用 $160\times120$ 网格。加密后，逻辑回归的锯齿明显减小，随机森林沿坐标轴的边缘仍保留。网格变化不影响模型及其验证准确率。[对照图 PDF](outputs/comparisons/vector/sampling_2d.pdf)

### 二维概率图的逐格对照

每张图固定一个模型。行对应四档网格，列对应三个物种。每个格子直接使用最近采样点的概率，不插值；所有子图使用同一范围和色标。可以对照最后一行与第 1 节的概率图：采样点相同，填色方法不同。

![逻辑回归：四档网格的逐格概率图](outputs/comparisons/logistic_probability_sampling.png)

![随机森林：四档网格的逐格概率图](outputs/comparisons/forest_probability_sampling.png)

[逻辑回归对照 PDF](outputs/comparisons/vector/logistic_probability_sampling.pdf) · [随机森林对照 PDF](outputs/comparisons/vector/forest_probability_sampling.pdf)

以 $N=172\,800$ 个格子中心为参考。对每个位置和每个物种，比较格子的填色值 $\tilde p_k(x_i)$ 与模型直接输出的概率 $p_k(x_i)$。表中的平均绝对误差以百分点计；0.01 的概率差为 1 个百分点。

$$
\operatorname{MAE}_{\mathrm{pp}} = \frac{100}{3N}\sum_{i=1}^N\sum_{k=1}^{3}\left|\tilde p_k(x_i)-p_k(x_i)\right|.
$$

| 采样网格 | 逻辑回归（百分点） | 随机森林（百分点） | 单档图 |
| --- | ---: | ---: | --- |
| 4 × 3 | 11.53 | 12.05 | [逻辑回归](outputs/comparisons/probability_grids/logistic_probabilities_4x3.png) · [随机森林](outputs/comparisons/probability_grids/forest_probabilities_4x3.png) |
| 13 × 9 | 3.02 | 3.29 | [逻辑回归](outputs/comparisons/probability_grids/logistic_probabilities_13x9.png) · [随机森林](outputs/comparisons/probability_grids/forest_probabilities_13x9.png) |
| 40 × 30 | 0.86 | 1.32 | [逻辑回归](outputs/comparisons/probability_grids/logistic_probabilities_40x30.png) · [随机森林](outputs/comparisons/probability_grids/forest_probabilities_40x30.png) |
| 160 × 120 | 0.21 | 0.34 | [逻辑回归](outputs/comparisons/probability_grids/logistic_probabilities_160x120.png) · [随机森林](outputs/comparisons/probability_grids/forest_probabilities_160x120.png) |

平均误差小，不代表每个位置的误差都小。以随机森林的 $40\times30$ 图为例，平均误差只有 1.32 个百分点，但 $A$ 点所在格给 *virginica* 的填色值为 0.43，比模型在 $A$ 点的输出 0.62 低 19 个百分点，最高概率的物种也变了。这一指标只衡量逐格近似；引用某处的概率时，应直接查模型。

### 三维网格密度和视角

![三档三维网格的概率图](outputs/comparisons/sampling_3d.png)

保持模型、视角、范围和颜色不变，只改变网格密度。用 $0.4\le q\le0.6$ 统计靠近分界的网格点：

| 网格尺寸 | 网格点数 | 近边界点数 | 占比 |
| --- | ---: | ---: | ---: |
| 5 × 7 × 5 | 175 | 13 | 7.43% |
| 11 × 15 × 11 | 1,815 | 126 | 6.94% |
| 17 × 23 × 17 | 6,647 | 472 | 7.10% |

图 6 选中间一档：粗网格在分界附近取点少，细网格又容易遮挡实测点。表里的占比只针对规则网格，不能解释为花朵的误判率。[采样图 PDF](outputs/comparisons/vector/sampling_3d.pdf)

![同一决策平面的三种正交视角](outputs/comparisons/views_3d.png)

从左到右的（仰角，方位角）分别为 (22°, −57°)、(21°, −126°)、(33°, −148°)。图 5、6 都采用中间视角。这个角度下，花瓣宽轴在左，花萼宽轴在右前方，便于并排比较。三个视角画的是同一个平面。[视角图 PDF](outputs/comparisons/vector/views_3d.pdf)

## 5. 训练中的平面变化（任务 4）

### 训练设置

扩展实验沿用任务 2 的 100 个样本和三个特征，但另训一个二分类模型。三个特征只减均值，不缩放。权重和偏置从零开始，程序以步长 2 做 200 轮全批量梯度下降。目标函数是平均二元交叉熵加 $0.01\lVert w\rVert^2/2$，不惩罚偏置；图中损失只画交叉熵。这里记录的是这次训练的参数，不是任务 2 求解器的内部轨迹。

### 平面与改判（图 7）

![图 7：首末轮决策平面、截面、训练损失和改判记录](outputs/task4/boundary_in_motion.png)

[图 7 PDF](outputs/task4/boundary_in_motion.pdf) · [改判记录 CSV](outputs/task4/prediction_switches.csv)

- **a：首末轮平面。** 虚线是第 1 轮的边界，灰面和实线是第 200 轮的边界，圆圈标出样本 F4。
- **b：经过 F4 的截面。** 取 $x_2=3.0$ cm，只画坐标确实落在截面上的 20 个样本。背景是第 200 轮的预测类别；斜纹区域表示首末轮的预测不同，不是置信区间，也不是训练中边界扫过的全部区域。
- **c、d：损失与改判。** 曲线记录每轮更新后的训练损失。色带记录四个样本在各轮的预测类别，数字是改判轮次。96 个样本的预测保持不变，其余 4 个各改变一次，分别发生在第 9、17、19、121 轮。

从第 1 轮到第 200 轮，平均交叉熵由 0.47298 降至 0.17208。第 50 轮的损失为 0.17837，已经完成总降幅的 97.9%。F4 是最晚改判的样本，真实物种为 *virginica*，坐标是 $(3.0,4.8,1.8)$ cm。模型给它的 $q$ 从第 120 轮的 0.499993 变为第 121 轮的 0.500003，刚好跨过 0.5；末轮也只有约 0.500433。首末轮在训练集上判对的样本数分别为 93 和 97，这两个数不能与二维实验的验证准确率直接比较。

### 法向和有向偏移（图 S1）

![图 S1：法向轨迹、有向偏移和相邻轮转角](outputs/task4/plane_kinematics.png)

[图 S1 PDF](outputs/task4/plane_kinematics.pdf) · [逐轮参数 CSV](outputs/task4/plane_trace.csv)

取样本均值 $c=(2.872,4.906,1.676)$ cm。将第 $t$ 轮平面写作 $n_t^\top(x-c)=d_t$，其中 $n_t=w_t/\lVert w_t\rVert$ 指向 $q$ 增大的方向。若 $b_t$ 是中心化后的偏置，则 $d_t=-b_t/\lVert w_t\rVert$。CSV 同时给出中心化和原坐标下的偏置。第 0 轮权重为零，法向未定义；因此第 1 轮的转角留空，不是零。

- **a：平均交叉熵。** 空心菱形标出第 50 轮，供四个子图对照，不代表算法在该轮收敛。
- **b：法向轨迹。** 横轴是方位角 $\theta_t=\operatorname{atan2}(n_3,n_2)$，纵轴是仰角 $\phi_t=\operatorname{atan2}(n_4,\sqrt{n_2^2+n_3^2})$。箭头指向后续轮次，每 10 轮标一个点。第 1、200 轮的法向相差 21.26°，第 50 轮与第 200 轮仍相差 4.18°。
- **c：有向偏移。** 第 50 轮为 −0.02011224 cm。实心圆标出最小值：第 60 轮、−0.02018455 cm。第 59、61 轮分别为 −0.02018420 和 −0.02018384 cm。若只看距离 $|d_t|$，第 1 轮最近（0 cm），第 60 轮最远。
- **d：相邻轮转角。** 程序直接计算相邻两个单位法向的夹角，未用 b 图上两点的距离近似。转角为 $\operatorname{atan2}(\lVert n_{t-1}\times n_t\rVert,n_{t-1}^{\top}n_t)$，换算成度后以对数刻度绘制。转角由第 2 轮的 1.2694°/轮降至第 200 轮的 0.00177°/轮。

## 图件与环境

- 六张独立图：[PDF 目录](outputs/vector/)。报告使用三张组合图：[二维决策区域](outputs/report/vector/regions_by_model.pdf)、[两模型的概率图](outputs/report/vector/probabilities_by_model.pdf)、[三维平面与概率](outputs/report/vector/spatial_pair.pdf)。对照图和训练图也有对应的 PDF 与 PNG。
- [数值文件](outputs/figure_data.json)包含混淆矩阵、验证集误判、平面参数、采样误差和软件版本。仓库所附结果生成于 Python 3.12.14、NumPy 2.5.5、Matplotlib 3.11.2 和 scikit-learn 1.9.1。
