#!/bin/bash
# One expert-iteration round. Collect DeepSeek's own proofs on 200 Lean Workbook problems (train split, screened
# against miniF2F); hold out every fifth problem's proofs; train on the rest; measure on the held-out proofs
# whether latent episodes and the hypernetwork lower the loss (ablate.py); let the trained prover pose and prove
# its own conjectures (conjecture.py); then the full miniF2F-test with the adapter and with plain DeepSeek, both
# shown solved analogs from the training proofs (--cases).
# Never train on runs/minif2f-*-traces.jsonl: they are benchmark-test proofs.
# PY picks the interpreter; STUBS, if set, goes first on PYTHONPATH.
cd "$(dirname "$0")"
export PYTHONPATH="${STUBS:+$STUBS:}."
PY=${PY:-python}
R=runs
mkdir -p $R
[ -f $R/lean-workbook-200.jsonl ] || $PY -c 'import random, sys; rows = open(sys.argv[1]).readlines(); open(sys.argv[2], "w").writelines(random.Random(0).sample(rows, 200))' ../data/train/lean/lean-workbook-v1.jsonl $R/lean-workbook-200.jsonl &&
$PY evaluate.py --data $R/lean-workbook-200.jsonl --entropy-threshold 1e9 --out $R/lw-collect.jsonl --traces $R/lw-traces.jsonl > $R/lw-collect.log 2>&1 &&
$PY -c '
import json, re, sys, zlib
train, held = open(sys.argv[2], "w"), open(sys.argv[3], "w")
for line in open(sys.argv[1]):  # by problem: a subgoal is named <problem>_<crc32 hex>
    name = re.sub(r"_[0-9a-f]{8}$", "", re.search(r"theorem (\S+)", json.loads(line)["completion"]).group(1))
    (held if zlib.crc32(name.encode()) % 5 == 0 else train).write(line)
' $R/lw-traces.jsonl $R/lw-train.jsonl $R/lw-heldout.jsonl &&
$PY train_bridge.py --data $R/lw-train.jsonl --out $R/ckpt-lw --epochs 2 --grad-accum 4 --latent-only > $R/train.log 2>&1
TRAIN_RC=$?
echo "train exit $TRAIN_RC" >> $R/pipeline.log
if [ "$TRAIN_RC" -eq 0 ] && [ -f "$R/ckpt-lw/latent.pt" ]; then
    $PY ablate.py --adapter $R/ckpt-lw --data $R/lw-heldout.jsonl > $R/ablate.log 2>&1
    echo "ablate exit $?" >> $R/pipeline.log
    $PY conjecture.py --adapter $R/ckpt-lw --seeds ../data/train/lean/lean-workbook-v1.jsonl --out $R/conjectures.jsonl > $R/conjectures.log 2>&1
    echo "conjecture exit $?" >> $R/pipeline.log
    $PY evaluate.py --data ../data/lean/minif2f-test.jsonl --adapter $R/ckpt-lw --cases $R/lw-train.jsonl --out $R/minif2f-trained.jsonl --traces $R/minif2f-trained-traces.jsonl > $R/minif2f-trained.log 2>&1
    echo "trained arm exit $?" >> $R/pipeline.log
fi
$PY evaluate.py --data ../data/lean/minif2f-test.jsonl --entropy-threshold 1e9 --cases $R/lw-train.jsonl --out $R/minif2f-base.jsonl --traces $R/minif2f-base-traces.jsonl > $R/minif2f-base.log 2>&1
echo "base arm exit $?" >> $R/pipeline.log
