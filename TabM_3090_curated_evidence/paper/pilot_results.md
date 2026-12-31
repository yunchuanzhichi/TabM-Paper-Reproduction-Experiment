# CPU 阶段实测记录

运行环境为当前对话的 Linux CPU 工作环境。PyTorch `2.7.1+cpu`，TabM `0.0.3`。

## 覆盖情况

- 小样本验证覆盖三个真实数据集。每个数据集抽取 2,000 条样本，训练种子为 0，完成 18 组主配置和 4 组补充配置。
- 全量数据预实验覆盖 Adult 和 California Housing，训练种子为 0，完成 12 组主配置和 3 组补充配置。
- 正式比较需要三个数据集的五种子结果。以下单种子指标用于核对实验流程，并估计 CPU 时间。

## 全量数据单种子结果

| 数据集 | 模型 | Adult ROC-AUC / California Housing RMSE | 训练时间（秒） | 可训练参数量 |
| --- | --- | ---: | ---: | ---: |
| Adult | MLP | 0.9104 | 3.06 | 30,722 |
| Adult | HistGradientBoosting | 0.9285 | 1.88 | — |
| Adult | TabM k=1 | 0.9113 | 2.56 | 31,214 |
| Adult | TabM k=4 | 0.9119 | 11.67 | 34,232 |
| Adult | TabM k=8 | 0.9124 | 23.09 | 38,256 |
| Adult | TabM k=16 | 0.9135 | 99.86 | 46,304 |
| Adult | 常数 | 0.5000 | 0.00 | — |
| Adult | 独立 MLP 集成 k=4 | 0.9111 | 8.42 | 122,888 |
| California Housing | MLP | 0.5117 | 4.33 | 17,793 |
| California Housing | HistGradientBoosting | 0.4294 | 0.77 | — |
| California Housing | TabM k=1 | 0.4991 | 4.67 | 18,185 |
| California Housing | TabM k=4 | 0.5058 | 13.53 | 20,516 |
| California Housing | TabM k=8 | 0.5157 | 22.05 | 23,624 |
| California Housing | TabM k=16 | 0.5147 | 51.74 | 29,840 |
| California Housing | 常数 | 1.1499 | 0.00 | — |

每组指标、验证曲线、预测和检查点可在 `results/cpu_pilot` 的数据集、模型、种子目录中核对。`results/smoke` 保存小样本记录及单独的图表。
