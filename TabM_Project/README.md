# TabM 课程期末项目

基于 `tabm==0.0.3` 的官方模型，在 Adult、Covertype、California Housing 上比较普通 MLP、HistGradientBoosting 和不同成员数量的 TabM。实验设计来自课程执行计划。指导书第 13–15 页待用原件核对。

## 云服务器运行

把项目包解压后进入 `TabM_Project`，在 Linux Web-SSH 中启动后台任务。

```bash
nohup bash scripts/run_server.sh > tabm-run.log 2>&1 &
tail -f tabm-run.log
```

启动脚本创建项目虚拟环境，优先复用服务器已经可用的 PyTorch，下载数据，实际训练小样本检查三个数据集，然后开始正式实验。`Ctrl+C` 可退出日志查看。重新运行同一命令会跳过设置一致且已成功的实验。若服务器存在多个 Python 环境，可在命令前加 `TABM_PYTHON=/path/to/python` 选择已装好 CUDA PyTorch 的 Python。`TABM_DEVICE=cuda:0` 可显式使用第一张显卡。

## 分步运行

建议 Python 3.10 或更高。Windows 可把下列命令中的 `python` 换成选定环境的 Python。PyTorch 的 GPU 安装请根据服务器支持的 CUDA 版本选择官方安装方式。

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_all.py --profile smoke --k 1 4
python scripts/run_all.py --list
python scripts/run_all.py --include-extras --device auto
python scripts/summarize.py
python scripts/plot_results.py
```

常用筛选方式

```bash
python scripts/run_all.py --datasets adult --models mlp hgb tabm --seeds 0 --k 1 4
python scripts/run_all.py --datasets covertype --models tabm --seeds 0 --k 16
python scripts/summarize.py --allow-partial
python scripts/plot_results.py --allow-partial
```

小样本结果进入 `results/smoke`，正式结果进入 `results/main`。如用不同硬件、数据来源或训练参数重复同一实验，请指定单独的 `--results-dir`。正常退出或断线后，可以用原命令继续未成功的实验。总控日志在 `tabm-run.log`，单次失败的堆栈保存在 `results/<profile>/failures`。

随包附带的实测记录见 `paper/pilot_results.md`。其中 `results/cpu_pilot` 收录当前工作环境的全量数据单种子预实验。服务器运行会将正式结果写到 `results/main`。

## 实验设计

| 项目 | 设置 |
| --- | --- |
| 数据集 | Adult 二分类、Covertype 七分类、California Housing 回归 |
| 划分 | 固定划分种子 42，训练 / 验证 / 测试约为 70% / 15% / 15%，分类使用分层划分 |
| 训练种子 | 0、1、2、3、4，共享相同数据划分 |
| 正式比较 | 普通 MLP、HistGradientBoosting、TabM k=1/4/8/16，共 90 组 |
| 补充比较 | 每个数据集一个常数基线，以及 Adult 上五组 4 个独立 MLP 的集成 |
| 预处理 | 训练集拟合数值填补和标准化、类别填补和独热编码。三个模型采用同份特征矩阵 |
| TabM | 官方 `arch_type="tabm"`，使用统一输入矩阵，仅改变成员数进行消融 |
| 验证 | 分类以验证集 LogLoss 选模型，回归以原单位 RMSE 选模型。测试集用于最终报告 |
| 效率 | 保存可训练参数量、训练时长、热身后批量推理时间、进程 RSS 与 CUDA 峰值分配量 |

神经网络的宽度和深度在不同 k 下保持一致。分类 TabM 对各成员各自计算交叉熵并求均值，推理时对各成员的 softmax 概率取平均。回归先用训练集标签做标准化，评价时还原数据集原单位。树模型的神经网络可训练参数量记为空，并保留检查点文件字节数。展示时间时请标注设备，GPU 神经模型与 CPU 树模型的耗时受硬件差异影响。

默认配置在 `configs/experiment.yaml`。Covertype 的正式耗时以目标机器的全量数据预实验记录为准。

## 产出

- `data/splits` 保存可复用的样本划分索引。
- 每次成功实验保存 `metrics.json`、`run.log`、`history.csv`、检查点及 `predictions.npz`。每条结果记录数据集、配置、种子、三组样本数、依赖版本及划分摘要。
- `results/tables` 保存均值、标准差、样本数、配置对比与成员差异数据。
- `results/figures` 保存由真实运行记录生成的图表。汇总默认要求完整正式网格。
- `paper` 包含课程报告稿与答辩要点。正式实验完成后，从汇总表填写数据、结果解释和人工核验记录，再生成提交版报告与幻灯片。

## 参考资料

- [TabM 论文](https://arxiv.org/abs/2410.24210)
- [TabM 官方实现](https://github.com/yandex-research/tabm)
- [官方训练示例](https://github.com/yandex-research/tabm/blob/main/example.ipynb)
