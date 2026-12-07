"""Where a proof attempt's wall time goes: decoder forward (step), the Python decode loop around it, and Lean.
Then a CUDA kernel breakdown of 64 batched decode steps.

    python profile_prover.py --data runs/ab/valid100.jsonl --limit 3 [--adapter ckpt]
"""
import argparse
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

import main
from latent_model import HybridLatentProver
from library import LemmaLibrary

spent = defaultdict(float)


def timed(name, fn, sync=False):
    def wrapper(*a, **k):
        start = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            if sync:
                torch.cuda.synchronize()
            spent[name] += time.perf_counter() - start
    return wrapper


def run():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--limit', type=int, default=3)
    ap.add_argument('--adapter')
    ap.add_argument('--entropy-threshold', type=float, default=1e9)
    ap.add_argument('--triton', action='store_true', help='decode matmuls through triton_nf4')
    main.model_arguments(ap)
    args = ap.parse_args()
    if args.triton:
        import triton_nf4
        triton_nf4.install()
    prover = HybridLatentProver.from_pretrained(args.model, adapter=args.adapter, entropy_threshold=args.entropy_threshold)
    main.TRACES = Path(os.devnull)  # benchmark proofs must never land in the default training file
    prover.step = timed('decoder forward', prover.step, sync=True)
    prover.generate = timed('generate (total)', prover.generate, sync=True)
    main.verify_many = timed('lean verify', main.verify_many)
    rows = [json.loads(line) for line in open(args.data)][:args.limit]
    start = time.perf_counter()
    for row in rows:
        spec = json.loads(row['task_spec'])
        with tempfile.TemporaryDirectory() as tmp:
            main.prove(spec['statement'], prover, LemmaLibrary(Path(tmp) / 'discovered.lean'), opens=spec.get('opens', ''))
    total = time.perf_counter() - start
    spent['decode loop overhead'] = spent['generate (total)'] - spent['decoder forward']
    for name, sec in sorted(spent.items(), key=lambda kv: -kv[1]):
        print(f'{name:24s} {sec:8.1f} s  {100 * sec / total:5.1f}%')
    print(f'{"wall":24s} {total:8.1f} s')

    # kernel breakdown: 64 decode steps at a typical batch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        HybridLatentProver.generate(prover, 'theorem t (a b : ℕ) : a + b = b + a := by', n=8, max_new_tokens=64)
    print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=15))
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=12))


if __name__ == '__main__':
    run()
