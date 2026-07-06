# 代码说明 — 选题9：集装箱港口通畅指数构建与多视图深度学习预测研究

《航运大数据理论与实战》期末课程设计 · 选题9：集装箱港口通畅指数（机理）

本文件夹按报告章节组织，与报告《基于真实 AIS 数据的港区船舶交通流多模型融合预测与运行状态评价研究》第2-5章一一对应。项目基于课程平台申请获取的真实 AIS 数据，完成 AIS 数据清洗、港区子区域划分、船舶交通流预测（ConvLSTM / ICLSGNet / GCN）、消融实验与通畅指数构建。

---

## 1. 目录结构与运行顺序

请严格按以下顺序运行，后一步依赖前一步生成的中间文件：

```text
01_数据清洗与港区分区_对应第2章/
├── hw11_ais_pipeline_portable.ipynb        ← 第1步
└── 01_extract_zone_channels.ipynb          ← 第2步（依赖第1步）

02_ConvLSTM网格密度预测_对应第3-4章/
└── hw12_ConvLSTM.ipynb                     ← 第3步

03_ICLSGNet三视图预测_对应第3-4章/
└── 02_hw14_real_iclsgnet.ipynb             ← 第4步（依赖第2步输出）

04_GCN多分区联合预测_对应第3-4章/
└── 03_hw16_real_gcn.ipynb                  ← 第5步（依赖第2步输出）

05_通畅指数计算_对应第5章/
└── 04_compute_passability_index.ipynb      ← 第6步（依赖第3/4/5步输出）
```

| 顺序 | 文件夹 | Notebook | 对应报告章节 | 作用 |
|---|---|---|---|---|
| 1 | `01_数据清洗与港区分区_对应第2章/` | `hw11_ais_pipeline_portable.ipynb` | 第2章 数据与预处理 | 读取原始 AIS CSV，完成基础清洗、Kalman 去漂移、DBSCAN 停泊识别 |
| 2 | `01_数据清洗与港区分区_对应第2章/` | `01_extract_zone_channels.ipynb` | 第2章、图4-1 | K-Means 划分8个港区子区域，生成 `real_channels_8.npy`、`real_channel_meta.csv` |
| 3 | `02_ConvLSTM网格密度预测_对应第3-4章/` | `hw12_ConvLSTM.ipynb` | 第3.2/4.2.3/4.3.1节 | 32×32网格密度序列，训练 LSTM 与 ConvLSTM 并对比（图4-2/4-3/4-4） |
| 4 | `03_ICLSGNet三视图预测_对应第3-4章/` | `02_hw14_real_iclsgnet.ipynb` | 第3.2/4.2.2/4.2.4节 | 读取 `real_channels_8.npy`，DTW 相似度分组 + 三视图消融（图4-5） |
| 5 | `04_GCN多分区联合预测_对应第3-4章/` | `03_hw16_real_gcn.ipynb` | 第3.2/4.3.2节 | 读取 `real_channels_8.npy`，图卷积多分区联合预测消融（图4-6） |
| 6 | `05_通畅指数计算_对应第5章/` | `04_compute_passability_index.ipynb` | 第5.1/5.2节 | 汇总以上模型输出，加权融合为0-100通畅指数（图5-1） |

> `01_extract_zone_channels.ipynb` 生成的真实8通道 VTF 数据是后续 `02_hw14_real_iclsgnet.ipynb` 和 `03_hw16_real_gcn.ipynb` 的主要输入文件，务必先运行。

---

## 2. 环境依赖

Python 3.x，主要依赖：`numpy`、`pandas`、`torch`（CUDA 可选）、`scikit-learn`、`matplotlib`。

---

## 3. 数据来源说明

本项目使用课程平台申请获取的真实船舶 AIS 数据：

| 项目 | 内容 |
|---|---|
| 原始文件名 | `AIS_177909985816974842_3929-1779099858924.csv` |
| 数据时间范围 | 2025-04-30 00:00:00 至 2025-05-29 23:59:59 |
| 原始记录数 | 4,437,844 条 |
| 基础清洗后记录数 | 4,437,055 条（剔除异常记录 789 条，占比 0.018%） |
| 唯一 MMSI 船舶数量 | 1,467 艘 |

## 4. 原始 AIS 大文件未上传的原因

1. 原始 AIS 文件记录数约 443.8 万条，文件体量较大，不适合作为课程提交包直接上传；
2. 课程提交清单要求提交"处理后的数据样本"，不要求提交原始大文件；
3. 原始数据来自课程平台，提交报告时应避免重复上传平台原始数据；
4. 为保证代码可读性和检查便利性，提交包中仅保留处理后的中间结果、统计表和样本数据文件（见 `5_数据/` 文件夹）。

如需完整复现实验，请先将原始 AIS 文件放置在 Notebook 所在工作目录下，再按第1节顺序依次运行各 Notebook。

---

## 5. 各 Notebook 详细说明

### 5.1 `hw11_ais_pipeline_portable.ipynb`（对应第2章）

**功能**：读取原始 AIS 数据 → 基础字段识别与清洗 → Kalman 滤波去漂移 → DBSCAN 辅助识别停泊/靠泊行为 → 输出清洗统计、参数调优结果与行为分类结果。

- 输入：`AIS_177909985816974842_3929-1779099858924.csv`
- 主要输出结果：

```text
基础清洗后记录数：4,437,055 条
唯一 MMSI 船舶数量：1,467 艘
仿真验证数据点数：412,891 条
仿真验证船舶数量：125 艘
Kalman 最优参数：k = 24
Kalman 精确率均值：0.1335
Kalman F1 均值：0.2304
```

### 5.2 `hw12_ConvLSTM.ipynb`（对应第3.2/4.2.3/4.3.1节）

**功能**：选取连续24小时真实样本 → 划分32×32网格 → 构建密度图序列 → 用5帧历史预测下一帧 → 对比普通 LSTM 与 ConvLSTM。

- 输入：`AIS_177909985816974842_3929-1779099858924.csv`
- 中间数据：24小时记录 140,258 条 → 筛选后 36,109 条有效记录，50 艘船舶，144 帧，密度序列 `(144,32,32)`，窗口化 X `(139,5,1,32,32)`，y `(139,1,32,32)`
- 输出文件：`loss_curves.png`、`prediction_compare.png`、`hw12_predictions.npz`
- 实验结果：

| 模型 | MSE（×1000） | MAE（×1000） | 峰值误差/m |
|---|---:|---:|---:|
| LSTM | 3.1782 | 20.0595 | 11367.32 |
| ConvLSTM | 0.4066 | 7.5060 | 3493.30 |

提升幅度：MSE↓87.21%，MAE↓62.58%，峰值定位误差↓69.27%。本 Notebook 同时对应报告 4.3.1 节"消融实验一：ConvLSTM 去除空间卷积"。

### 5.3 `01_extract_zone_channels.ipynb`（对应第2章、图4-1）

**功能**：读取真实 AIS 数据 → K-Means 划分8个港区子区域 → 按30分钟粒度统计交通流 → 构建真实8通道 VTF 时间序列 → 保存后续 ICLSGNet / GCN 所需输入文件。

- 输入：`AIS_177909985816974842_3929-1779099858924.csv`
- 输出文件：`real_channels_8.npy`、`real_channel_meta.csv`、`zone_channels_overview.png`、`zone_map.png`
- 港区分区数量：8个，总时间帧数：1,440帧，时间粒度：30分钟/帧

| 通道编号 | 原始分区 | 记录数 | 角色 |
|---|---:|---:|---|
| 通道0 | zone 1 | 1,086,157 | 主航道/主锚地 |
| 通道1 | zone 0 | 834,111 | 辅助区域 |
| 通道2 | zone 5 | 798,870 | 辅助区域 |
| 通道3 | zone 6 | 682,292 | 辅助区域 |
| 通道4 | zone 4 | 290,311 | 辅助区域 |
| 通道5 | zone 7 | 287,147 | 辅助区域 |
| 通道6 | zone 3 | 245,697 | 辅助区域 |
| 通道7 | zone 2 | 213,259 | 辅助区域 |

> 本 Notebook 是真实数据版 hw14 与 hw16 的前置步骤，生成的 `real_channels_8.npy` 是后续两个 Notebook 的核心输入。

### 5.4 `02_hw14_real_iclsgnet.ipynb`（对应第3.2/4.2.2/4.2.4节）

**功能**：读取真实8通道 VTF 数据 → 计算目标通道0与其余通道的 DTW 距离 → 选择最相似辅助通道 → 构建并比较 M1（LSTM，仅时序）/ M2（CNN+LSTM，时序+空间）/ M3（ICLSGNet，时序+空间+相似度）三个模型。

- 输入：`real_channels_8.npy`、`real_channel_meta.csv`
- 输出文件：`hw14_real_predictions.npz`、`hw14_real_ablation.png`

DTW 相似度结果：

| 候选辅助通道 | DTW 距离 | 相似度权重 ω |
|---|---:|---:|
| 通道1 | 4.83 | 0.0080 |
| 通道2 | 2.80 | 0.0607 |
| 通道3 | 4.59 | 0.0101 |
| 通道4 | 9.35 | 0.0001 |
| 通道5 | 8.35 | 0.0002 |
| 通道6（最相似，入选） | 1.76 | 0.1729 |
| 通道7 | 2.38 | 0.0929 |

模型结果：

| 模型 | 结构说明 | MAE | RMSE | 相对 M1 提升 |
|---|---|---:|---:|---:|
| M1 | LSTM，仅时序视图 | 0.0283 | 0.0356 | 0.0% |
| M2 | CNN+LSTM，时序+空间视图 | 0.0286 | 0.0360 | -1.1% |
| M3 | ICLSGNet，时序+空间+相似度视图 | 0.0277 | 0.0357 | +2.0% |

本 Notebook 将原始 hw14 中的模拟航道数据替换为真实 AIS 派生数据，用于报告第4章 ICLSGNet 三视图实验。

### 5.5 `03_hw16_real_gcn.ipynb`（对应第3.2/4.3.2节）

**功能**：读取真实8通道 VTF 数据 → 用 DTW 距离构建通道间邻接矩阵 → 将8个港区子区域视为图节点 → 比较独立 LSTM（M0）与 GCN（M_GCN）→ 按港区关联强度分组对比。

- 输入：`real_channels_8.npy`、`real_channel_meta.csv`
- 输出文件：`hw16_real_predictions.npz`、`hw16_real_ablation.png`

每个分区最相似邻居：

| 通道 | 最相似邻居 | DTW | 邻接权重 A |
|---|---|---:|---:|
| 通道0 | 通道6 | 1.76 | 0.501 |
| 通道1 | 通道3 | 1.10 | 0.434 |
| 通道2 | 通道3 | 1.69 | 0.333 |
| 通道3 | 通道1 | 1.10 | 0.429 |
| 通道4 | 通道5 | 1.01 | 0.679 |
| 通道5 | 通道4 | 1.01 | 0.513 |
| 通道6 | 通道7 | 1.73 | 0.411 |
| 通道7 | 通道6 | 1.73 | 0.586 |

模型结果：

| 模型 | 平均 MAE | 总体相对提升 |
|---|---:|---:|
| M0 独立 LSTM | 0.0209 | — |
| M_GCN | 0.0210 | -0.42% |

分组结果：

| 分组 | 通道构成 | M_GCN 相对 M0 平均提升 |
|---|---|---:|
| 高关联分区组 | 通道6、3、1、5 | +1.15% |
| 低关联分区组 | 通道2、0、4、7 | -0.58% |

本 Notebook 用于报告第4章 GCN 消融实验：GCN 在全部港区上总体提升不明显，但在高关联分区组存在正向收益。

### 5.6 `04_compute_passability_index.ipynb`（对应第5.1/5.2节）

**功能**：读取前序模型输出 → 融合主航道拥堵度、全港繁忙度、模型置信度和网格密度 → 构建0—100区间的集装箱港口通畅指数 → 输出通畅指数曲线和统计结果。

- 输入：`real_channels_8.npy`、`real_channel_meta.csv`、`hw12_predictions.npz`、`hw14_real_predictions.npz`、`hw16_real_predictions.npz`
- 输出文件：`passability_index.npz`、`passability_index.png`、`port_clearance_index_result.csv`

通畅指数统计结果：样本量28，均值36.9，最低值22.0，最高值51.0

子项权重：

| 子项 | 含义 | 权重 |
|---|---|---:|
| W1 | 主航道拥堵度 | 0.35 |
| W2 | 全港繁忙度 | 0.25 |
| W3 | 模型置信度 | 0.15 |
| W4 | 网格密度 | 0.25 |

本 Notebook 对应报告第5章业务建议部分，用于支撑通畅指数预警阈值和调度建议。

---

## 6. Matplotlib 论文级图表风格说明

为满足课程报告"可视化升级"要求，建议在所有生成图表的 Notebook 中统一使用以下配置（放在导入依赖之后、`plt.figure()`/`plt.subplots()` 之前）：

```python
import matplotlib.pyplot as plt
import matplotlib as mpl

MAIN_BLUE = "#1A2B4A"
CYAN = "#00C9D4"
AMBER = "#FAC775"
GREY = "#8FA3B0"

mpl.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["figure.dpi"] = 150
mpl.rcParams["savefig.dpi"] = 300
mpl.rcParams["font.size"] = 11
mpl.rcParams["axes.titlesize"] = 13
mpl.rcParams["axes.labelsize"] = 11
mpl.rcParams["legend.fontsize"] = 10
mpl.rcParams["axes.edgecolor"] = "#444444"
mpl.rcParams["grid.color"] = "#D0D0D0"
mpl.rcParams["grid.linestyle"] = "--"
mpl.rcParams["grid.alpha"] = 0.6
```

> 若不配置中文字体，中文标题会显示为方块（tofu box），这是本项目此前踩过的坑，务必在每个生成图表的 Notebook 开头加上字体配置。

建议重点应用于：

| Notebook | 建议应用原因 |
|---|---|
| `01_extract_zone_channels.ipynb` | 生成 `zone_channels_overview.png`、`zone_map.png`，需统一配色和图例 |
| `hw12_ConvLSTM.ipynb` | 生成 `loss_curves.png`、`prediction_compare.png`，需统一折线图和热力图风格 |
| `02_hw14_real_iclsgnet.ipynb` | 生成 `hw14_real_ablation.png`，需统一三模型消融图配色 |
| `03_hw16_real_gcn.ipynb` | 生成 `hw16_real_ablation.png`，需统一 GCN 消融图配色 |
| `04_compute_passability_index.ipynb` | 生成 `passability_index.png`，需增加均值线、阈值线和图例 |

`hw11_ais_pipeline_portable.ipynb` 若只输出统计表和日志可不强制修改；若导出轨迹图/DBSCAN停泊点图/行为分类图，建议同样使用此配色方案。

---

## 7. 主要输出文件汇总

| 输出文件 | 来源 Notebook | 用途 |
|---|---|---|
| `real_channel_meta.csv` | `01_extract_zone_channels.ipynb` | 8个港区子区域元数据 |
| `real_channels_8.npy` | `01_extract_zone_channels.ipynb` | 真实8通道 VTF 序列 |
| `zone_channels_overview.png` | `01_extract_zone_channels.ipynb` | 8通道 VTF 时间序列图（图4-1） |
| `zone_map.png` | `01_extract_zone_channels.ipynb` | 港区 K-Means 空间分区图（图2-5） |
| `loss_curves.png` | `hw12_ConvLSTM.ipynb` | LSTM 与 ConvLSTM 损失曲线（图4-3） |
| `prediction_compare.png` | `hw12_ConvLSTM.ipynb` | 网格密度预测结果对比图（图4-4） |
| `hw12_predictions.npz` | `hw12_ConvLSTM.ipynb` | ConvLSTM/LSTM 预测结果数组 |
| `hw14_real_predictions.npz` | `02_hw14_real_iclsgnet.ipynb` | ICLSGNet 预测结果数组 |
| `hw14_real_ablation.png` | `02_hw14_real_iclsgnet.ipynb` | ICLSGNet 三视图消融实验图（图4-5） |
| `hw16_real_predictions.npz` | `03_hw16_real_gcn.ipynb` | GCN 预测结果数组 |
| `hw16_real_ablation.png` | `03_hw16_real_gcn.ipynb` | GCN 图结构消融实验图（图4-6） |
| `passability_index.npz` | `04_compute_passability_index.ipynb` | 通畅指数原始数组 |
| `passability_index.png` | `04_compute_passability_index.ipynb` | 通畅指数变化图（图5-1） |
| `port_clearance_index_result.csv` | `04_compute_passability_index.ipynb` | 通畅指数统计结果 |

---

## 8. 运行注意事项

1. 若需从头复现完整流程，应先将原始 AIS 文件放置在 Notebook 工作目录下；
2. 若只检查模型结果，可使用提交包 `5_数据/` 中的处理后中间结果文件；
3. Notebook 运行时应保持相对路径一致，建议按第1节的文件夹顺序逐一进入运行；
4. 原始 AIS 大文件未包含在提交包中（见第4节说明）；
5. 所有报告用图均已单独整理至 `4_可视化/` 文件夹；
6. 处理后数据样本已整理至 `5_数据/` 文件夹。

---

## 9. 与课程报告章节对应关系

| 报告章节 | 对应代码 |
|---|---|
| 第2章 数据与预处理 | `hw11_ais_pipeline_portable.ipynb`、`01_extract_zone_channels.ipynb` |
| 第3章 方法与模型 | `hw12_ConvLSTM.ipynb`、`02_hw14_real_iclsgnet.ipynb`、`03_hw16_real_gcn.ipynb` |
| 第4章 实验结果与分析 | `hw12_ConvLSTM.ipynb`、`02_hw14_real_iclsgnet.ipynb`、`03_hw16_real_gcn.ipynb` |
| 第5章 结论与建议 | `04_compute_passability_index.ipynb` |

---

## 10. 项目结论概述

本项目基于真实 AIS 数据完成了集装箱港口通畅指数构建。实验结果表明：ConvLSTM 在网格密度预测任务中相较普通 LSTM 具有明显优势（MSE↓87.21%、MAE↓62.58%、峰值定位误差↓69.27%）；ICLSGNet 在真实 VTF 数据上相较 LSTM 基线取得小幅提升（MAE 相对提升2.0%）；GCN 在高关联分区组存在一定正向效果（+1.15%），但总体收益有限（-0.42%）。最终构建的通畅指数将多个模型结果转化为港口调度人员可理解的0—100分综合评价指标，为港口调度、拥堵预警提供量化依据。
