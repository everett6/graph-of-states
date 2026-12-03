"""Pass rate of the graph search on a Lean task file, e.g. data/lean/minif2f-test.jsonl (rows with
`id` and `task_spec` = {"statement", "opens"}). Each problem gets a fresh discovered-lemma library, so
results do not depend on problem order. Appends one JSON line per problem to --out (an interrupted run
resumes) and every verified proof to --traces: the model's own proofs, the training data for train_bridge.py.
"""
import argparse
import json
import re
import tempfile
import time
from pathlib import Path

import torch

import main
from latent_model import HybridLatentProver
from library import CaseMemory, LemmaLibrary


def run():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--traces', default=str(main.TRACES))
    ap.add_argument('--limit', type=int, help='first N problems only')
    main.model_arguments(ap)
    ap.add_argument('--adapter')
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--entropy-threshold', type=float, help='latent trigger in nats (default: the adapter\'s calibrated value, else 2.2); 1e9 turns it off')
    ap.add_argument('--latent-noise', type=float, default=0.1)
    ap.add_argument('--cases', help='traces JSONL of training proofs shown as solved analogs (library.CaseMemory)')
    args = ap.parse_args()
    if args.cases and 'minif2f' in args.cases.lower():
        ap.error('--cases must hold training proofs: benchmark proofs in the prompt leak answers')
    main.TRACES = Path(args.traces)
    out = Path(args.out)
    done = {json.loads(line)['id'] for line in out.read_text().splitlines()} if out.exists() else set()
    rows = [json.loads(line) for line in open(args.data)][:args.limit]
    prover = HybridLatentProver.from_pretrained(args.model, adapter=args.adapter,
                                                entropy_threshold=args.entropy_threshold, latent_noise=args.latent_noise)
    cases = CaseMemory(args.cases) if args.cases else None
    for row in rows:
        if row['id'] in done:
            continue
        spec, start, logs = json.loads(row['task_spec']), time.time(), []
        with tempfile.TemporaryDirectory() as tmp:
            proof = main.prove(spec['statement'], prover, LemmaLibrary(Path(tmp) / 'discovered.lean'),
                               rounds=args.rounds, opens=spec.get('opens', ''), log=logs.append, cases=cases)
        episodes = sum(int(x) for line in logs for m in [re.search(r'latent episodes \[([^\]]*)\]', line)]
                       if m for x in m.group(1).split(',') if x.strip())
        cut = [tuple(map(int, m.groups())) for line in logs for m in [re.search(r'truncated (\d+)/(\d+)', line)] if m]
        with out.open('a') as f:
            f.write(json.dumps({'id': row['id'], 'proved': proof is not None,
                                'seconds': round(time.time() - start), 'latent_episodes': episodes,
                                'truncated': sum(t for t, _ in cut), 'samples': sum(n for _, n in cut),
                                'proof': proof}) + '\n')
        print(f'{row["id"]}: {"proved" if proof else "failed"} ({time.time() - start:.0f} s, latent {episodes})',
              flush=True)
    results = [json.loads(line) for line in out.read_text().splitlines()]
    total_ep = sum(r.get('latent_episodes', 0) for r in results)
    cut = f"{sum(r.get('truncated', 0) for r in results)}/{sum(r.get('samples', 0) for r in results)}"
    print(f'{sum(r["proved"] for r in results)}/{len(results)} proved ({total_ep} latent episodes, {cut} samples '
          f'cut off at max_new_tokens); '
          f'peak VRAM reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB')


if __name__ == '__main__':
    run()
