"""Do the latent episodes and the hypernetwork help? Next-token loss on verified proofs the adapter was not
trained on, with the same weights three ways: latent off, latent on with the hypernetwork off, and both on.
Latent blocks go where training puts them (train_bridge.cut_points), so the same tokens are scored in all
three; a lower loss with latent on means the thoughts carry information the following tokens need. Prints
per-token loss and the paired per-proof difference (mean and standard error) against latent off.
"""
import argparse
import json
import math

import torch

from latent_model import HybridLatentProver
from main import model_arguments
from train_bridge import cut_points, encode, latent_loss

ARMS = ('latent off', 'latent, no hypernetwork', 'latent + hypernetwork')


def ablate(prover, rows, max_len=768, max_blocks=4):
    """{arm: per-token loss}, {arm: per-proof loss differences vs latent off}, proofs with latent blocks."""
    sums, diffs, with_blocks, tokens = dict.fromkeys(ARMS, 0.0), {a: [] for a in ARMS[1:]}, 0, 0
    try:
        with torch.no_grad():
            for row in rows:
                embeds, comp = encode(prover, row, max_len)
                cuts = cut_points(prover, embeds, comp, max_blocks)
                with_blocks += bool(cuts)
                tokens += comp.shape[1]
                loss = {}
                for arm in ARMS:
                    prover.hyper.reset()
                    if arm == 'latent, no hypernetwork':  # thoughts no longer write weights
                        prover.hyper.update = lambda *args, **kw: None
                    loss[arm] = latent_loss(prover, embeds, comp, cuts if arm != 'latent off' else [], backward=False)
                    vars(prover.hyper).pop('update', None)
                    sums[arm] += loss[arm] * comp.shape[1]
                for arm in ARMS[1:]:
                    diffs[arm].append(loss[arm] - loss['latent off'])
    finally:
        vars(prover.hyper).pop('update', None)
    return {a: v / max(tokens, 1) for a, v in sums.items()}, diffs, with_blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='held-out traces JSONL ({"prompt", "completion"})')
    model_arguments(ap)
    ap.add_argument('--adapter', required=True, help='train_bridge.py output directory')
    ap.add_argument('--entropy-threshold', type=float, help='where latent blocks go (default: the adapter\'s)')
    ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--max-len', type=int, default=768)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.data) if line.strip()][:args.limit]
    prover = HybridLatentProver.from_pretrained(args.model, adapter=args.adapter, loop=args.loop,
                                                entropy_threshold=args.entropy_threshold, latent_noise=0.0)
    prover.eval()
    loss, diffs, with_blocks = ablate(prover, rows, args.max_len)
    report = {'proofs': len(rows), 'proofs_with_latent_blocks': with_blocks, 'loss_per_token': loss}
    for arm, d in diffs.items():
        mean = sum(d) / max(len(d), 1)
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / max(len(d) - 1, 1) / max(len(d), 1))
        report[f'{arm} minus latent off'] = {'mean': mean, 'se': se, 'proofs_better': sum(x < 0 for x in d)}
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
