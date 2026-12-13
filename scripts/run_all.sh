#!/bin/bash
cd /c/Users/user/baku_reviewer_work
PY=/c/Users/user/.vscode/appno_1_transfer/.venv/Scripts/python.exe
while [ ! -s download_log.txt ]; do sleep 30; done
for m in convnext custom resnet50 effb0 effb3; do
  $PY scripts/train_torch.py --model $m --crop road --out results --workers 0 > logs_${m}_road.txt 2>&1
done
$PY scripts/train_torch.py --model convnext --crop full --out results --workers 0 > logs_convnext_full.txt 2>&1
echo ALLDONE > run_all_done.txt
