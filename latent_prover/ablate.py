"""Do the latent episodes and the hypernetwork help? Next-token loss on verified proofs the adapter was not
trained on, with the same weights four ways: latent off, latent on with the hypernetwork off, both on, and
both on with random thoughts. Latent blocks go where training puts them (train_bridge.cut_points), so the same
tokens are scored in every arm. Deleting the thoughts also deletes their positions, so a lower loss with latent
on can come from the extra positions alone; the random arm keeps the positions, step counts and norms and
replaces only what the thoughts say (the content test of latent-CoT critiques, arXiv 2610.21182). The thoughts
carry information the following tokens need only if real ones beat random ones. Prints per-token loss and paired
per-proof differences (mean and standard error).
"""
import argparse
import json
import math

import torch

from latent_model import HybridLatentProver
from main import model_arguments
from train_bridge import cut_points, encode, latent_loss

ARMS = ('latent off', 'latent, no hypernetwork', 'latent + hypernetwork', 'latent, random thoughts')


def randomize(z):
    """Random directions with the norms of z."""
    # shortcut: random directions lie off the embedding manifold; if they score worse than no thoughts,
    # thoughts taken from another proof are the tighter control
    r = torch.randn_like(z)
    return r * (z.norm(dim=-1, keepdim=True) / r.norm(dim=-1, keepdim=True))


def ablate(prover, rows, max_len=768, max_blocks=4):
    """{arm: per-token loss}, {arm: per-proof loss differences vs latent off}, proofs with latent blocks."""
    sums, diffs, with_blocks, tokens = dict.fromkeys(ARMS, 0.0), {a: [] for a in ARMS[1:]}, 0, 0
    torch.manual_seed(0)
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
                    elif arm == 'latent + hypernetwork':  # record where each episode stops...
                        halts = []
                        prover.halted = lambda *a, real=prover.halted, out=halts: out.append(real(*a)) or out[-1]
                    elif arm == 'latent, random thoughts':  # ...to stop there again while thinking noise
                        prover.halted = lambda *a, replay=iter(halts): next(replay)
                        prover.latent = lambda h, logits, real=prover.latent: randomize(real(h, logits))
                    loss[arm] = latent_loss(prover, embeds, comp, cuts if arm != 'latent off' else [], backward=False)
                    vars(prover.hyper).pop('update', None)
                    vars(prover).pop('halted', None)
                    vars(prover).pop('latent', None)
                    sums[arm] += loss[arm] * comp.shape[1]
                for arm in ARMS[1:]:
                    diffs[arm].append(loss[arm] - loss['latent off'])
    finally:
        vars(prover.hyper).pop('update', None)
        vars(prover).pop('halted', None)
        vars(prover).pop('latent', None)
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
    prover = HybridLatentProver.from_pretrained(args.model, adapter=args.adapter,
                                                entropy_threshold=args.entropy_threshold, latent_noise=0.0)
    prover.eval()
    loss, diffs, with_blocks = ablate(prover, rows, args.max_len)
    report = {'proofs': len(rows), 'proofs_with_latent_blocks': with_blocks, 'loss_per_token': loss}
    content = [a - b for a, b in zip(diffs['latent + hypernetwork'], diffs['latent, random thoughts'])]
    for label, d in [*((f'{arm} minus latent off', d) for arm, d in diffs.items()),
                     ('latent + hypernetwork minus random thoughts', content)]:
        mean = sum(d) / max(len(d), 1)
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / max(len(d) - 1, 1) / max(len(d), 1))
        report[label] = {'mean': mean, 'se': se, 'proofs_better': sum(x < 0 for x in d)}
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
