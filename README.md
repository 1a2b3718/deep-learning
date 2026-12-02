# 无人机功率预测

根据课程《期末考核说明》，使用提供的飞行记录预测每条记录的电功率 `power`（W）。

## 四项任务

| 任务 | 内容 | 状态与交付 |
| --- | --- | --- |
| 1 | 数据检查、按航次划分与共享特征工程 | **已完成**：[数据与特征说明](深度学习/uav_power_project/任务1_数据与特征说明.md)、固定划分、共享代码 |
| 2 | 传统模型训练、验证与全数据重训 | **已完成**：[模型实验报告](深度学习/uav_power_project/任务2_模型实验报告.md)、模型、验证预测及结果 |
| 3 | 深度学习模型及对比实验 | **待完成**：MLP，可进一步尝试 TCN/RNN；沿用同一航次划分，提交权重与同口径实验结果 |
| 4 | 预测接口、说明文档和最终集成 | **待完成**：统一 `predict.py` CLI、CPU 离线自测、最终依赖、PDF 与提交包 |

完整职责、交付物、约束及交接关系见 [四项任务分工](深度学习/uav_power_project/任务分工.md)。

## 已完成结果

原始训练数据包含 394 航次、836,547 行。按平台与载荷分层，以完整航次固定划分：
训练 315 航次，验证 79 航次。主指标为逐航次平均 MAE。

| 模型 | 验证逐航次平均 MAE（W） |
| --- | ---: |
| 平台与载荷分组中位数基线 | 88.7523 |
| CatBoost，原始特征 | 21.9158 |
| CatBoost，工程特征 | **18.9776** |

选中 51 个特征的 CatBoost，按选定的 1000 轮在全部 394 航次重训并保存。
上述成绩来自固定留出验证模型，验证集也用于模型选择，尚无课堂测试成绩。
详细辅助指标、小样本限制及误差分析见实验报告。

![验证结果](深度学习/uav_power_project/artifacts/validation_overview.png)

## 运行与交接

Python 3.12。在终端进入项目目录后安装依赖：

```bash
cd 深度学习/uav_power_project
python -m venv .venv
```

激活虚拟环境后执行：

```bash
python -m pip install -r requirements.txt
python prepare_data.py
python -m unittest -v test_pipeline
python train_models.py
python verify_model.py
python make_report.py
```

Windows PowerShell 激活方式：`.\.venv\Scripts\Activate.ps1`。
Linux/macOS 激活方式：`source .venv/bin/activate`。
默认读取仓库已有的上级目录数据压缩包，也可使用 `--data` 指定数据位置。
不重新训练时，可直接加载仓库中的模型，见 [项目使用说明](深度学习/uav_power_project/README.md)。

后续任务 3 复用 `artifacts/flight_split.csv` 和 `evaluation.py`。
任务 4 复用 `features.py`、`model_utils.py` 和 `artifacts/models/best_full_data.cbm`。
当前 Python 预测接口已检查无目标列输入、分航次/合并预测一致性及打乱行后的对齐；统一提交 CLI 仍由任务 4 实现。

## 目录

```text
深度学习/
  期末考核说明.pptx         # 仓库原有文件
  期末考核数据集.zip       # 仓库原有文件
  uav_power_project/
    任务分工.md
    任务1_数据与特征说明.md
    任务2_模型实验报告.md
    features.py
    prepare_data.py
    evaluation.py
    train_models.py
    model_utils.py
    test_pipeline.py
    verify_model.py
    make_report.py
    requirements.txt
    artifacts/             # 固定划分、模型、验证结果及报告图
```

仅使用课程提供数据；`flight`、`segment`、`t` 用于分组、排序和对齐，不作为模型输入。
历史特征不跨航次或连续片段，保留全部地面与起降记录。
最终模型及预处理须在课程截止前冻结，课堂不拟合或调参。
