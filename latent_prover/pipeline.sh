#!/bin/bash
# Expert-iteration round: collect DeepSeek's own proofs on 200 Lean Workbook problems (train split, screened
# against miniF2F), train on them, then the full miniF2F-test with the adapter and with plain DeepSeek.
# Never train on runs/minif2f-*-traces.jsonl: they are benchmark-test proofs.
# PY picks the interpreter; STUBS, if set, goes first on PYTHONPATH.
cd "$(dirname "$0")"
export PYTHONPATH="${STUBS:+$STUBS:}."
PY=${PY:-python}
R=runs
mkdir -p $R
[ -f $R/lean-workbook-200.jsonl ] || $PY -c 'import random, sys; rows = open(sys.argv[1]).readlines(); open(sys.argv[2], "w").writelines(random.Random(0).sample(rows, 200))' ../data/train/lean/lean-workbook-v1.jsonl $R/lean-workbook-200.jsonl &&
$PY evaluate.py --data $R/lean-workbook-200.jsonl --entropy-threshold 1e9 --out $R/lw-collect.jsonl --traces $R/lw-traces.jsonl > $R/lw-collect.log 2>&1 &&
$PY train_bridge.py --data $R/lw-traces.jsonl --out $R/ckpt-lw > $R/train.log 2>&1 &&
$PY evaluate.py --data ../data/lean/minif2f-test.jsonl --adapter $R/ckpt-lw --out $R/minif2f-trained.jsonl --traces $R/minif2f-trained-traces.jsonl > $R/minif2f-trained.log 2>&1
echo "trained arm exit $?" >> $R/pipeline.log
$PY evaluate.py --data ../data/lean/minif2f-test.jsonl --entropy-threshold 1e9 --out $R/minif2f-base.jsonl --traces $R/minif2f-base-traces.jsonl > $R/minif2f-base.log 2>&1
echo "base arm exit $?" >> $R/pipeline.log
