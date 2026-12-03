"""Task 4 end-to-end CLI checks with targets removed and shuffled rows."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import load_training, KEYS

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--python",default=sys.executable)
    parser.add_argument("--script",type=Path,default=ROOT/"predict.py")
    parser.add_argument("--label",default="project")
    args=parser.parse_args()
    args.script=args.script.resolve()
    if Path(args.python).exists():
        args.python=str(Path(args.python).resolve())
    work=ROOT.parent/".work"/"submission_test"
    inputs=work/"inputs"
    inputs.mkdir(parents=True,exist_ok=True)
    for old in inputs.glob("*.csv"):
        old.unlink()
    data=load_training(ROOT.parent/"期末考核数据集.zip")
    split=pd.read_csv(ROOT/"artifacts/flight_split.csv")
    # One validation flight from every platform, plus a multi-segment flight.
    flights=split[split.split=="validation"].groupby("platform").head(1).flight.tolist()
    multi=split[(split.split=="validation") & (split.segments>1)]
    if not multi.empty:
        flights.append(multi.iloc[0].flight)
    flights=list(dict.fromkeys(flights))
    probe=data[data.flight.isin(flights)].copy()
    for i,(flight,group) in enumerate(probe.groupby("flight")):
        group.drop(columns="power").sample(frac=1,random_state=42).to_csv(inputs/f"arbitrary_{i}.csv",index=False)
    target=work/(args.label+"_predictions.csv")
    started=time.perf_counter()
    command=[args.python,str(args.script.resolve()),"--input",str(inputs),"--output",str(target)]
    result=subprocess.run(command,cwd=work,capture_output=True,text=True,check=True)
    pred=pd.read_csv(target)
    assert list(pred.columns)==KEYS+["power_pred"]
    assert len(pred)==len(probe) and not pred.duplicated(KEYS).any()
    assert pred.power_pred.notna().all() and np.isfinite(pred.power_pred).all() and pred.power_pred.ge(0).all()
    aligned=probe.merge(pred,on=KEYS,validate="one_to_one",how="outer",indicator=True)
    assert len(aligned)==len(probe) and aligned['_merge'].eq('both').all()
    invalid=subprocess.run([args.python,str(args.script.resolve()),"--input",str(inputs),"--output",str(args.script.parent/"forbidden.csv")],cwd=work,capture_output=True,text=True)
    assert invalid.returncode!=0 and not (args.script.parent/"forbidden.csv").exists()
    empty=work/"empty"
    empty.mkdir(exist_ok=True)
    invalid_empty=subprocess.run([args.python,str(args.script.resolve()),"--input",str(empty),"--output",str(work/"empty.csv")],cwd=work,capture_output=True,text=True)
    assert invalid_empty.returncode!=0
    report=dict(label=args.label,flights=flights,rows=len(pred),cpu_only=True,
                no_target_input=True,shuffled_input=True,non_script_working_directory=True,
                exact_key_coverage=True,finite_nonnegative_predictions=True,
                output_inside_submission_rejected=True,empty_input_rejected=True,
                seconds=time.perf_counter()-started,
                refit_training_rows_mae_not_validation=float((aligned.power-aligned.power_pred).abs().mean()),
                prediction_summary={key:value for key,value in json.loads(result.stdout).items() if key!='output'})
    artifact=ROOT/"artifacts"/"submission_check.json"
    checks=json.loads(artifact.read_text(encoding="utf-8")) if artifact.exists() else {}
    checks[args.label]=report
    artifact.write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()
