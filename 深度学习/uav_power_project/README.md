# 无人机功率预测：任务 1、2

四项工作及后续交接见 `任务分工.md`。
本目录完成数据检查、航次划分、共享特征和传统模型实验。
深度学习与最终提交 CLI 分别属于任务 3、4。

## 运行

Python 3.12。当前已在 `.venv` 安装依赖，可直接在本目录运行：

```powershell
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -m unittest -v test_pipeline
.\.venv\Scripts\python.exe -u train_models.py
.\.venv\Scripts\python.exe verify_model.py
.\.venv\Scripts\python.exe make_report.py
```

在其他机器建立环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

默认读取上级目录的 `期末考核数据集.zip`。两项主脚本都支持 `--data`，可指定压缩包或解压后的数据目录。
训练参数可通过 `--threads`、`--raw-iterations`、`--engineered-iterations` 调整。
默认线程数为 10，原始特征最多训练 600 轮，工程特征最多训练 1000 轮。
重新运行训练会覆盖本目录对应的实验结果，不修改原始数据。

## 文件与交接

| 文件 | 用途 |
| --- | --- |
| `features.py` | 数据加载与共用特征，训练及预测调用同一实现 |
| `prepare_data.py` | 数据检查、按航次分层划分 |
| `evaluation.py` | 航次等权权重、主指标与辅助指标 |
| `train_models.py` | 基线、两种特征实验、模型选择及全部数据重训 |
| `model_utils.py` | 供后续任务调用的模型加载与 DataFrame 预测接口 |
| `test_pipeline.py` | 目标隔离、时序边界和评价指标测试 |
| `make_report.py` | 根据已完成实验生成中文结果报告和图 |
| `artifacts/flight_split.csv` | 所有模型复用的固定航次名单 |
| `artifacts/model_comparison.csv` | 相同验证集上的模型对比 |
| `artifacts/validation_predictions.csv` | 真实功率与各模型的验证预测 |
| `artifacts/*_per_flight.csv` | 各模型逐航次指标 |
| `artifacts/models/*_validation.cbm` | 仅使用 315 个训练航次的留出验证模型 |
| `artifacts/models/best_full_data.cbm` | 选择好轮数后，使用全部 394 航次重训的模型 |
| `artifacts/model_metadata.json` | 模型参数、特征顺序、依赖版本和数据/代码校验值 |

任务 3 必须沿用 `flight_split.csv`，在相同验证航次上比较逐航次平均 MAE。
任务 4 可以使用以下 Python 接口，后续再封装 PPT 要求的 CLI：

```python
from model_utils import load_full_model, predict_frame

model, metadata = load_full_model()
# df 是测试输入 DataFrame，可没有 power 列。
prediction = predict_frame(df, model, metadata)
result = df[["flight", "segment", "t"]].copy()
result["power_pred"] = prediction
```

预测截断负值到 0，不做其他人工修改。
留出验证分数来自相应验证模型；全部数据重训模型尚未在课堂测试集上评估。
当前 `requirements.txt` 覆盖本阶段训练与报告，后续整合神经网络时须补充实际依赖。
