# 01 数据清洗与港区分区（对应报告第2章）

运行顺序：`hw11.ipynb` → `01_extract_zone_channels.ipynb`

- `hw11.ipynb`：输入原始 AIS CSV；输出基础清洗后的 DataFrame、Kalman/DBSCAN 参数验证结果（对应报告表2-2、图2-3截图来源）。
- `01_extract_zone_channels.ipynb`：输入 hw11 清洗后的数据；用 K-Means 划分8个港区子区域，输出 `real_channels_8.npy`（供后续 02/03 号 notebook 使用）、`real_channel_meta.csv`，以及图4-1、图2-4、图2-5。
