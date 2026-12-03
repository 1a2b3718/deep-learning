"""Build task 3/4 reports and a dataset-free, editable submission bundle."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

from evaluation import evaluate

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    neural = ROOT / "artifacts" / "neural"
    comparison = pd.read_csv(neural / "comparison.csv")
    blends = pd.read_csv(neural / "blend_comparison.csv")
    selection = json.loads((ROOT / "artifacts" / "selection.json").read_text(encoding="utf-8"))
    metadata = json.loads((neural / "best_full_data.json").read_text(encoding="utf-8"))
    base = pd.read_csv(ROOT / "artifacts" / "model_comparison.csv")
    saved = pd.read_csv(neural / "validation_predictions.csv")
    for row in comparison.itertuples():
        recomputed = (saved.power-saved[row.model]).abs().groupby(saved.flight).mean().mean()
        # float32 CSV serialization can round predictions by a few micro-W.
        np.testing.assert_allclose(recomputed, row.flight_macro_mae_w, rtol=1e-7, atol=1e-5)
    baseline_predictions = pd.read_csv(ROOT / "artifacts" / "validation_predictions.csv")
    joined = saved.merge(baseline_predictions[["flight","segment","t","catboost_engineered"]],
                         on=["flight","segment","t"],validate="one_to_one")
    assert len(joined)==len(saved)
    for row in blends.itertuples():
        prediction=(1-row.neural_weight)*joined.catboost_engineered+row.neural_weight*joined[selection['selected_neural_model']]
        recomputed=(joined.power-prediction).abs().groupby(joined.flight).mean().mean()
        np.testing.assert_allclose(recomputed,row.flight_macro_mae_w,rtol=1e-7,atol=1e-5)
    selected_prediction = ((1-selection['neural_weight'])*joined.catboost_engineered
                           + selection['neural_weight']*joined[selection['selected_neural_model']])
    flight_info = pd.read_csv(ROOT/'artifacts/flight_split.csv')
    score_input = joined.merge(flight_info[['flight','platform','payload_level']],on='flight',validate='many_to_one')
    selected_metrics, selected_per_flight = evaluate(score_input,selected_prediction)
    (ROOT/'artifacts/selected_validation_metrics.json').write_text(json.dumps(selected_metrics,indent=2),encoding='utf-8')
    selected_per_flight.to_csv(ROOT/'artifacts/selected_validation_per_flight.csv',index=False)
    selected_output=joined[['flight','segment','t','power']].copy()
    selected_output['power_pred']=selected_prediction
    selected_output.to_csv(ROOT/'artifacts/selected_validation_predictions.csv',index=False)
    rows = ["# 任务 3：神经网络与融合实验", "", "固定使用 315 个训练航次、79 个验证航次，与任务 2 一致。",
            "预处理的数值裁剪上下界（0.1%/99.9%）、均值、标准差和类别列表仅在训练侧拟合。",
            "目标按固定常数 300 W 缩放，AdamW 优化航次等权 MAE，每组最多 40 轮，8 轮无改善提前停止。", "",
            "| 配置 | 选定轮数 | 逐航次平均 MAE W | RMSE W | R² |", "| --- | ---: | ---: | ---: | ---: |"]
    for r in comparison.itertuples():
        rows.append(f"| {r.model} | {r.best_epoch} | {r.flight_macro_mae_w:.4f} | {r.row_rmse_w:.4f} | {r.row_r2:.5f} |")
    rows += ["", "两组配置：[128,64]、学习率 0.001；[256,128,64]、学习率 0.0005。批大小均为 4096，种子 20261203。",
             "结构、学习率同时改变，因此属于配置比较，不是单变量消融。", "",
             "| 神经网络权重 | 融合后的逐航次平均 MAE W |", "| ---: | ---: |"]
    for r in blends.itertuples():
        rows.append(f"| {r.neural_weight:.2f} | {r.flight_macro_mae_w:.4f} |")
    rows += ["", f"最终选择 **{selection['type']}**，神经网络权重 **{selection['neural_weight']}**，验证主指标 **{selection['flight_macro_mae_w']:.4f} W**。",
             f"最佳神经网络按 {metadata['best_epoch']} 轮在全部 394 航次重训，完整预处理参数随模型保存。",
             "CatBoost 全数据模型来自任务 2。融合权重及模型选择均在同一验证集完成，不能把该分数视为独立测试成绩。", "",
             "## 下一轮调参", "", "先查看各航次误差和训练曲线，再调整学习率、网络宽度或正则化，每次保存参数和同口径结果。",
             "若反复使用这 79 航次选择配置，应补充航次级交叉验证。不要对课堂测试输入拟合标准化或调参。",
             "模型、预处理和权重冻结后只需重新执行任务 4 检查，不必重新训练预测封装。"]
    (ROOT / "任务3_神经网络实验报告.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    font_file=Path('C:/Windows/Fonts/simhei.ttf')
    if font_file.exists():
        pdfmetrics.registerFont(TTFont('ReportCN',str(font_file)))
        font_name='ReportCN'
    else:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        font_name='STSong-Light'
    body = ParagraphStyle("BodyCN", fontName=font_name, fontSize=10.5, leading=16, spaceAfter=9,wordWrap='CJK')
    title = ParagraphStyle("TitleCN", parent=body, fontSize=20, leading=28, spaceAfter=18)
    heading = ParagraphStyle("HeadingCN", parent=body, fontSize=14, leading=20, spaceBefore=8, spaceAfter=12)
    story = []
    def para(text, style=body):
        story.append(Paragraph(escape(text), style))
    def table(data, widths):
        cells = [[Paragraph(escape(str(cell)), body) for cell in row] for row in data]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,0), colors.HexColor("#EAF1F8")),
                              ("LINEBELOW", (0,0),(-1,0), .6, colors.HexColor("#7A8FA4")),
                              ("VALIGN", (0,0),(-1,-1), "TOP"), ("TOPPADDING", (0,0),(-1,-1),5),
                              ("BOTTOMPADDING", (0,0),(-1,-1),5)]))
        story.extend([t, Spacer(1,12)])
    para("无人机功率预测：方法与运行说明", title)
    para("2026-12-03  /  课程期末考核", body)
    para("一、数据与验证", heading)
    para("仅使用课程提供数据：394 航次、836,547 行。输入为当前飞行状态、任务设置和相对风观测，输出功率，单位 W。全部地面与起降记录保留。")
    para("按平台和载荷分层，将完整航次划分为训练 315 航次、验证 79 航次，随机种子 20261202。主指标为先计算每航次 MAE，再对航次等权平均。所有模型沿用同一划分。")
    para("A 平台载荷 2 仅两航次，本划分两边各一个；D 平台无载荷 2。26 个航次含多个连续片段，差分、窗口和能量积分均不跨片段。")
    para("二、特征与预处理", heading)
    para("共用 features.py 构造 51 个特征，包括原始输入、风分量、速度和姿态派生量、单步变化率、滞后值和 5/15 点历史均值。历史窗口仅含当前与过去观测。flight、segment、t 仅用于分组、排序和对齐，power 不参与特征。")
    para("CatBoost 直接处理类别列。神经网络对数值作训练侧分位裁剪及标准化，对类别作训练侧列表的独热编码，目标除以固定常数 300。最终重训时仅在全部课程训练数据重新拟合预处理，测试输入不拟合任何参数。")
    story.append(PageBreak())
    para("三、模型比较与最终选择", heading)
    data = [["模型", "航次 MAE (W)", "RMSE (W)"]]
    for r in base[base.model.str.startswith("catboost")].itertuples():
        data.append([r.model, f"{r.flight_macro_mae_w:.4f}", f"{r.row_rmse_w:.4f}"])
    for r in comparison.itertuples():
        data.append([r.model, f"{r.flight_macro_mae_w:.4f}", f"{r.row_rmse_w:.4f}"])
    data.append(['最终融合',f"{selected_metrics['flight_macro_mae_w']:.4f}",f"{selected_metrics['row_rmse_w']:.4f}"])
    table(data, [250,100,100])
    para("CatBoost 参数：深度 7，学习率 0.08，MAE 损失，L2 正则 5，1000 轮，训练时按航次等权赋样本权重。")
    para("MLP 两组隐藏层分别为 128/64 与 256/128/64，ReLU，AdamW，学习率分别 0.001 与 0.0005，权重衰减 0.0001，批大小 4096，最多 40 轮，验证连续 8 轮未改善停止。")
    table([["神经网络融合权重", "航次 MAE (W)"]] + [[f"{r.neural_weight:.2f}", f"{r.flight_macro_mae_w:.4f}"] for r in blends.itertuples()], [250,200])
    para(f"最终类型：{selection['type']}。神经网络权重 {selection['neural_weight']:.2f}，CatBoost 权重 {1-selection['neural_weight']:.2f}。选择时验证主指标 {selection['flight_macro_mae_w']:.4f} W。负值预测统一截为 0。")
    para(f"MLP 按最佳 {metadata['best_epoch']} 轮在全部 394 航次重训。CatBoost 也已按固定轮数在全部训练数据重训。验证分数来自留出模型，不是全数据重训模型的独立测试成绩。")
    story.append(PageBreak())
    para("四、环境与运行", heading)
    para("Python 3.12。核心版本：numpy 2.3.5，pandas 3.0.1，catboost 1.2.10，PyTorch " + metadata["torch_version"] + "。完整依赖见 requirements.txt，报告生成另用 requirements-dev.txt。CPU 推理，无需联网。首次安装依赖需要网络。")
    para("安装：python -m pip install -r requirements.txt")
    para("预测：python predict.py --input <测试输入目录> --output <输出CSV路径>")
    para("程序读取输入目录下全部 CSV，不固定航次数。模型文件相对脚本目录定位。输出必须放在提交目录以外。输出为 flight、segment、t、power_pred 四列，覆盖每条输入记录，预测单位 W，无空值。")
    para("五、自测与复现", heading)
    para("下述实验复现及课程数据自测在完整仓库、课程数据就位时运行。提交包单独执行预测无需携带训练数据。")
    para("运行 python check_submission.py：从验证航次构造删去 power 的模拟输入，打乱行，并在其他工作目录执行预测；检查键覆盖、行数、有限预测、禁止提交目录内输出及多个文件读取。")
    para("额外使用独立虚拟环境安装核心依赖并执行预测。测试记录见 artifacts/submission_check.json。模拟数据来自已有课程训练集，自测主要检查接口；全数据模型在这些航次上的误差不作为泛化成绩。")
    para("复现顺序：prepare_data.py，train_models.py，train_neural.py，check_submission.py，finalize_submission.py。固定划分见 artifacts/flight_split.csv。修改参数后需保存新模型与预处理、重新选择并执行提交检查。")
    para("六、提交与限制", heading)
    para("提交包含预测程序、训练与特征代码、模型、依赖、方法说明和验证摘要，不含数据集。提交前将文件夹及压缩包按课程规则改为 DL期末考核-姓名-学号，并填写本人信息。原始 PPT 未填写截止日期，以课程通知为准。")
    para("本轮仅两组 MLP 和五个预先指定融合比例，非充分超参数搜索，也未做交叉验证。固定验证集参与模型选择，课堂测试表现未知。最终模型、标准化及融合权重必须在截止前冻结，课堂只能预测，不能调参或拟合。")
    def footer(canvas, doc):
        canvas.setFont(font_name,9)
        canvas.setFillColor(colors.HexColor("#607080"))
        canvas.drawString(48,28,"无人机功率预测 · 方法与运行说明")
        canvas.drawRightString(A4[0]-48,28,str(doc.page))
    pdf = output / "说明文档.pdf"
    SimpleDocTemplate(str(pdf), pagesize=A4, rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=48).build(story,onFirstPage=footer,onLaterPages=footer)
    submission = output / "DL期末考核_提交材料"
    submission.mkdir(exist_ok=True)
    files = ["predict.py", "features.py", "evaluation.py", "model_utils.py", "neural_model.py",
             "prepare_data.py", "train_models.py", "train_neural.py", "test_pipeline.py", "test_neural.py", "check_submission.py", "requirements.txt",
             "任务分工.md", "任务1_数据与特征说明.md", "任务2_模型实验报告.md", "任务3_神经网络实验报告.md", "任务4_预测与提交说明.md"]
    for name in files:
        shutil.copy2(ROOT/name, submission/name)
    for name in ["selection.json","model_metadata.json","flight_split.csv","model_comparison.csv","submission_check.json",
                 "selected_validation_metrics.json","selected_validation_per_flight.csv"]:
        dest = submission/"artifacts"/name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT/"artifacts"/name,dest)
    for source in [ROOT/"artifacts/models/best_full_data.cbm",neural/"best_full_data.pt",neural/"best_full_data.json"]:
        dest = submission/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
    for source in [ROOT/"artifacts/validation_overview.png", ROOT/"artifacts/split_summary.csv",
                   ROOT/"artifacts/numeric_summary.csv", ROOT/"artifacts/data_audit.json",
                   neural/"comparison.csv", neural/"blend_comparison.csv"]:
        dest = submission/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
    shutil.copy2(pdf,submission/pdf.name)
    manifest = {str(p.relative_to(submission)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in submission.rglob("*") if p.is_file() and p.name!="SHA256SUMS.json"}
    (submission/"SHA256SUMS.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    bundle = output/"DL期末考核_提交材料.zip"
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(submission.rglob("*")):
            if path.is_file():
                z.write(path,Path(submission.name)/path.relative_to(submission))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        assert not any(n.endswith((".csv.zip", ".pptx")) or "/train/" in n or ".venv" in n for n in z.namelist())
    print(json.dumps(dict(pdf=str(pdf),bundle=str(bundle),selection=selection),ensure_ascii=False))


if __name__ == "__main__":
    main()
