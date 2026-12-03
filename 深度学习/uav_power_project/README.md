# 无人机功率预测：四项任务

四项工作及后续交接见 `任务分工.md`。
本目录包括数据检查、航次划分、共享特征、传统模型、MLP 对比及最终提交 CLI。
任务 3 的结果见 `任务3_神经网络实验报告.md`。提交包与 PDF 见 `output/`。

## 运行

Python 3.12。激活虚拟环境后可在本目录运行：

```powershell
python prepare_data.py
python -m unittest -v test_pipeline test_neural
python -u train_models.py
python -u train_neural.py
python verify_model.py
python check_submission.py
python make_report.py
python finalize_submission.py
```

在其他机器建立环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

若需生成报告图与 PDF，另执行 `python -m pip install -r requirements-dev.txt`。
PyTorch 使用 CPU 版本，无需 CUDA。首次安装依赖需要联网，预测过程不联网、不拟合。

## 最终预测

```powershell
python predict.py --input C:\test_inputs --output C:\results\predictions.csv
```

输入目录内全部 CSV 会合并处理，输出须放在本项目或提交材料目录以外。
输出列为 `flight,segment,t,power_pred`，覆盖每条输入记录，单位 W。
模型与预处理从脚本相对目录加载，方案和融合权重读取 `artifacts/selection.json`。
`model_utils.py` 的接口仅表示 CatBoost 分量，最终预测应使用 `predict.py`。

## 任务 3 调参与任务 4 复测

先运行两组预设 MLP，比对固定验证集并检查历史曲线。下一轮可以调整 `train_neural.py` 中
`configs` 的隐藏层、学习率、批大小等，或通过 `--epochs` 调整最大轮数。
运行前备份 `artifacts/neural` 和 `artifacts/selection.json`，避免覆盖上一轮实验。
反复调参后建议增加航次级交叉验证。课堂测试输入不能用于拟合标准化、调参或挑选权重。
每次更新模型后重跑 `check_submission.py` 和 `finalize_submission.py`，后者将重新生成 PDF 和提交包。
任务 4 自身主要检查接口、依赖和打包，不是训练任务。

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
| `neural_model.py` | MLP、训练拟合的预处理和 CPU 推理 |
| `train_neural.py` | 两组 MLP、融合权重比较和最佳 MLP 全数据重训 |
| `predict.py` | 最终统一离线 CPU 预测接口 |
| `check_submission.py` | 去目标、乱序、多航次、异地工作目录和错误输入端到端检查 |
| `finalize_submission.py` | 生成中文实验说明、PDF 和不含数据集的提交包 |
| `test_pipeline.py` | 目标隔离、时序边界和评价指标测试 |
| `make_report.py` | 根据已完成实验生成中文结果报告和图 |
| `artifacts/flight_split.csv` | 所有模型复用的固定航次名单 |
| `artifacts/model_comparison.csv` | 相同验证集上的模型对比 |
| `artifacts/validation_predictions.csv` | 真实功率与各模型的验证预测 |
| `artifacts/*_per_flight.csv` | 各模型逐航次指标 |
| `artifacts/models/*_validation.cbm` | 仅使用 315 个训练航次的留出验证模型 |
| `artifacts/models/best_full_data.cbm` | 选择好轮数后，使用全部 394 航次重训的模型 |
| `artifacts/model_metadata.json` | 模型参数、特征顺序、依赖版本和数据/代码校验值 |

任务 3 沿用 `flight_split.csv`，在相同验证航次上比较逐航次平均 MAE。
若仅调用 CatBoost 分量，可使用以下 Python 接口；最终方案用上面的 `predict.py`：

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
`requirements.txt` 包含 CPU 预测与模型训练核心依赖，`requirements-dev.txt` 增加报告生成依赖。
提交前须把目录及压缩包改成 `DL期末考核-姓名-学号`，当前材料没有填写个人姓名和学号。
