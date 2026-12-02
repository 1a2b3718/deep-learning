"""Summarize completed experiments and independently check saved predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main():
    comparison = pd.read_csv(ARTIFACTS / "model_comparison.csv")
    metadata = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    winner = metadata["selected_validation_model"]
    per_flight = pd.read_csv(ARTIFACTS / f"{winner}_per_flight.csv")
    predictions = pd.read_csv(ARTIFACTS / "validation_predictions.csv")
    split = pd.read_csv(ARTIFACTS / "flight_split.csv")
    validation_flights = set(split.loc[split.split == "validation", "flight"])
    assert set(predictions.flight) == validation_flights
    assert len(predictions) == int(split.loc[split.split == "validation", "rows"].sum())
    assert not predictions.duplicated(["flight", "segment", "t"]).any()
    # Recompute the primary score independently from the saved row predictions.
    for _, row in comparison.iterrows():
        saved_score = (predictions.power - predictions[row.model]).abs().groupby(predictions.flight).mean().mean()
        np.testing.assert_allclose(saved_score, row.flight_macro_mae_w, rtol=1e-10, atol=1e-9)
    platform = per_flight.groupby("platform").agg(flights=("flight", "size"), mae_w=("mae_w", "mean"))
    platform.to_csv(ARTIFACTS / "best_validation_by_platform.csv")
    strata = per_flight.groupby(["platform", "payload_level"]).agg(flights=("flight", "size"), mae_w=("mae_w", "mean"))
    strata.to_csv(ARTIFACTS / "best_validation_by_platform_payload.csv")
    truth = predictions.power.to_numpy()
    pred = predictions[winner].to_numpy()
    residual = pred - truth
    error_summary = {
        "absolute_error_percentiles_w": {str(p): float(np.percentile(np.abs(residual), p)) for p in [50, 90, 95, 99]},
        "mean_signed_error_w": float(residual.mean()),
        "prediction_rows": len(predictions), "validation_flights": len(validation_flights),
        "saved_prediction_metric_recalculation_passed": True,
    }
    (ARTIFACTS / "verification.json").write_text(json.dumps(error_summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    labels = comparison.model.str.replace("_", " ")
    axes[0].barh(labels, comparison.flight_macro_mae_w, color="#2c6e9e")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean of per-flight MAE (W), lower is better")
    axes[0].set_title("Same 79-flight validation split")
    for i, value in enumerate(comparison.flight_macro_mae_w):
        axes[0].text(value + 1, i, f"{value:.2f}", va="center", fontsize=9)
    axes[0].set_xlim(0, comparison.flight_macro_mae_w.max() * 1.18)
    rng = np.random.default_rng(20261202)
    sample = rng.choice(len(truth), min(12000, len(truth)), replace=False)
    axes[1].scatter(truth[sample], pred[sample], s=3, alpha=.15, color="#2c6e9e", rasterized=True)
    limit = max(truth.max(), pred.max())
    axes[1].plot([0, limit], [0, limit], color="black", linewidth=1)
    axes[1].set(xlabel="Actual power (W)", ylabel="Predicted power (W)", title=winner.replace("_", " "))
    fig.savefig(ARTIFACTS / "validation_overview.png", dpi=160)
    plt.close(fig)

    best = comparison.set_index("model").loc[winner]
    raw_score = comparison.set_index("model").loc["catboost_raw"]
    baseline = comparison.set_index("model").loc["platform_payload_median", "flight_macro_mae_w"]
    reduction = (1 - best.flight_macro_mae_w / baseline) * 100
    lines = [
        "# 任务 2：传统模型训练与验证", "",
        f"固定留出验证集为 79 个完整航次、{len(predictions):,} 行，训练部分为 315 个航次。",
        "主指标先计算各航次的平均绝对误差，再对航次取算术平均。训练样本按航次等权赋权。", "",
        "## 同一验证集上的实验", "",
        "| 模型 | 逐航次平均 MAE（W） | 逐行 RMSE（W） | 逐行 R² | 平均航次能量相对误差 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in comparison.iterrows():
        lines.append(f"| {row.model} | {row.flight_macro_mae_w:.4f} | {row.row_rmse_w:.4f} | {row.row_r2:.5f} | {row.mean_absolute_energy_relative_error:.2%} |")
    lines += ["", f"选出的模型为 **{winner}**，逐航次平均 MAE 为 **{best.flight_macro_mae_w:.4f} W**。",
              f"相较平台与载荷分组中位数基线，主指标降低约 {reduction:.2f}%。",
              "常数均值与中位数也按航次等权计算，不能直接与采用其他划分或权重的常数基线数值等同。", "",
              "## 选定配置", "", "```json", json.dumps(metadata["parameters"], ensure_ascii=False, indent=2), "```", "",
              f"共 {len(metadata['feature_columns'])} 个特征，类别列为 {', '.join(metadata['categorical_features'])}。",
              "两组模型采用同一随机种子和验证集，最大轮数分别为 600、1000，验证 MAE 连续 100 轮未改善时提前停止。",
              "两组的特征和最大轮数同时变化，因此本实验是模型配置比较，不是严格的单变量特征消融。提前停止依据未截断预测的 MAE，表中分数使用最终的非负截断预测。",
              "验证时选择最优轮数，随后按这个固定轮数在全部 394 航次重训，保存为 `artifacts/models/best_full_data.cbm`。",
              "输出预测仅把负功率截断为 0，未使用功率标签推断地面状态。", "",
              "## 平台分组表现", "", "| 平台 | 验证航次数 | 逐航次平均 MAE（W） |", "| --- | ---: | ---: |"]
    for name, row in platform.iterrows():
        lines.append(f"| {name} | {int(row.flights)} | {row.mae_w:.4f} |")
    lines += ["", "## 误差最高的验证航次", "",
              "| 航次 | 平台 | 载荷等级 | MAE（W） |", "| --- | --- | ---: | ---: |"]
    for row in per_flight.sort_values("mae_w", ascending=False).head(5).itertuples(index=False):
        lines.append(f"| {row.flight} | {row.platform} | {row.payload_level} | {row.mae_w:.4f} |")
    lines += ["", "后续任务 3 可优先分析 C 平台误差，并保持相同验证划分。",
              "若根据这些航次反复设计模型，仍需新增航次级验证或交叉验证以检查选择偏差。"]
    lines += ["", "## 零功率与非零功率", "",
              f"验证集真实功率为零的行，MAE 为 {best.zero_power_mae_w:.4f} W。",
              f"真实功率大于零的行，MAE 为 {best.positive_power_mae_w:.4f} W。",
              "这些是按真实功率划分的事后误差统计，不把所有零功率行严格等同于某个飞行阶段。", "",
              f"原始特征模型的零功率行 MAE 为 {raw_score.zero_power_mae_w:.4f} W，平均航次能量相对误差为 {raw_score.mean_absolute_energy_relative_error:.2%}。",
              "本次工程特征模型在考核主指标上更好，但上述两项辅助结果稍差，不能据此声称所有阶段和所有指标均改善。", "",
              "## 特征重要性", "", "以下数值是 CatBoost 的模型重要性，不代表因果关系。", "",
              "| 特征 | 重要性 |", "| --- | ---: |"]
    importance = pd.read_csv(ARTIFACTS / f"{winner}_importance.csv").head(12)
    lines += [f"| {r.feature} | {r.importance:.4f} |" for r in importance.itertuples(index=False)]
    lines += ["", "## 验证与使用限制", "",
              "- 已从保存的逐行预测独立重算全部模型的主指标，并检查验证航次覆盖、预测行数和唯一键。",
              "- 完成模型保存与加载后的预测一致性检查。分组、行对齐、未来数据隔离和指标单元测试见 `test_pipeline.py`。",
              "- 能量用每个 segment 内的梯形积分再按航次相加，不跨时间间断；真能量为零的航次不计算相对误差。",
              "- 本次为单次固定留出验证，验证集参与轮数和模型选择。尚未做多折验证，也没有独立测试成绩。",
              "- A 平台载荷 2 在验证集仅一个航次，其误差不宜作为稳定的泛化估计。D 平台载荷 2 没有训练样本。",
              "- 全数据重训模型的课堂测试表现未知，报告分数来自仅用训练侧 315 航次拟合的模型。",
              "- 尚未完成任务 3 的神经网络，也尚未完成任务 4 的提交 CLI 和最终 PDF。", "",
              "![验证模型对比与预测散点](artifacts/validation_overview.png)", "",
              "## 交接", "",
              "任务 3 复用 `artifacts/flight_split.csv` 及 `evaluation.evaluate` 比较模型。",
              "任务 4 使用 `model_utils.load_full_model` 和 `model_utils.predict_frame`，并复用 `features.py`。",
              "环境版本、特征顺序、模型参数、数据与特征代码校验值均保存在 `artifacts/model_metadata.json`。"]
    (ROOT / "任务2_模型实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"selected_model": winner, "flight_macro_mae_w": best.flight_macro_mae_w,
                      "saved_predictions_verified": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
