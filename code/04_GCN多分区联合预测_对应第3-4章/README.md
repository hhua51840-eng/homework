# 04 GCN 多分区联合预测（对应报告第3.2/4.3.2节）

`03_hw16_real_gcn.ipynb`：输入 01 号 notebook 生成的 `real_channels_8.npy`；以 DTW 相似度 softmax 归一化作为图邻接权重，训练 M0(独立LSTM) 与 M_GCN 并按港区关联强度分组对比（对应表4-4、表4-5、图4-6）。
本 notebook 即报告 4.3.2 节"消融实验二：GCN 去除图卷积"的实验来源。
