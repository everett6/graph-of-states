"""QLoRA training of everything the prover adds to the LM, within 12 GB: the latent bridge, the
hypernetwork, the <bot>/<eot> embeddings and rank-16 LoRA adapters.

Traces are JSONL rows {"prompt", "completion"}. Latent
blocks `<bot> [latents] <eot>` are inserted before the completion positions where the model's next-token
entropy exceeds the threshold (the inference rule), each block's length follows the inference stop rule,
the loss is next-token CE on the completion, and the latent chain is truncated every 2 steps (TBPTT: the
recurrent hidden state is detached). Each window (a latent block and the completion segment after it) is
backpropagated on its own and the KV cache is then detached (Transformer-XL style): every step keeps its own
copy of the cache for the backward pass, about 0.5 MB per token per step on a 7B model, so a whole sequence
with its latent blocks does not fit in 12 GB. The prompt is fixed context (no gradient).
Uses PEFT (Unsloth is not required).
"""
import argparse
import contextlib
import json
import math
import random
from pathlib import Path

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache

from latent_model import HybridLatentProver
from main import TRACES, model_arguments

TBPTT = 2  # latent steps between detaches


class _CheckpointedMLP(torch.nn.Module):
    """Wrap a decoder layer MLP with activation checkpointing while keeping KV caching intact."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled():
            if kwargs:
                return checkpoint(lambda *a: self.mlp(*a, **kwargs), *args, use_reentrant=False)
            return checkpoint(self.mlp, *args, use_reentrant=False)
        return self.mlp(*args, **kwargs)


@contextlib.contextmanager
def checkpoint_mlps(model):
    """Temporarily checkpoint each decoder layer's MLP; restores originals on exit."""
    originals = [(layer, layer.mlp) for layer in model.get_decoder().layers]
    for layer, mlp in originals:
        layer.mlp = _CheckpointedMLP(mlp)
    try:
        yield
    finally:
        for layer, mlp in originals:
            layer.mlp = mlp


def encode(prover, row, max_len):
    """(prompt embeddings (1, P, D), completion ids (1, C)). `prompt` is the exact model input text
    (main.py writes it already chat-formatted)."""
    tok, dev = prover.tok, prover.special.device
    c = tok(row['completion'], add_special_tokens=False).input_ids[:max_len - 1] + [tok.eos_token_id]
    p, room = tok(row['prompt'], add_special_tokens=False).input_ids, max(2, max_len - len(c))
    if len(p) > room:  # shortcut: cuts the middle (lemmas, feedback) to keep the statement and instructions
        p = p[:room // 3] + p[len(p) - (room - room // 3):]
    embeds = prover.embed(torch.tensor([p], device=dev)).detach()  # nothing trainable in plain text
    return embeds, torch.tensor([c], device=dev)


def completion_entropy(prover, prompt_embeds, comp, chunk=64):
    """Masked next-token entropy at each completion position (entry t is the prediction of comp[t])."""
    with torch.no_grad():
        h = prover.model.get_decoder()(inputs_embeds=torch.cat([prompt_embeds, prover.embed(comp)], 1),
                                       use_cache=False).last_hidden_state
        comp_h = h[0, prompt_embeds.shape[1] - 1:-1]
        head = prover.model.get_output_embeddings()
        chunks = [prover.entropy(prover.mask(head(comp_h[i:i + chunk]))) for i in range(0, len(comp_h), chunk)]
        return torch.cat(chunks) if chunks else comp_h.new_empty(0, dtype=torch.float32)


def cut_points(prover, prompt_embeds, comp, max_blocks):
    """Completion indices t >= 1 whose prediction is high-entropy, highest first (at most max_blocks)."""
    ent = completion_entropy(prover, prompt_embeds, comp)
    cands = [(e, t) for t, e in enumerate(ent.tolist()) if t >= 1 and e > prover.entropy_threshold]
    return sorted(t for _, t in sorted(cands, reverse=True)[:max_blocks])


def think(prover, cache):
    """<bot>, latent steps until the inference stop rule fires, <eot>. Returns the <eot> hidden state (1, 1, D)."""
    bot, eot = (torch.tensor([[t]], device=prover.special.device) for t in (prover.bot_id, prover.eot_id))
    h, logits = prover.step(prover.embed(bot), cache)
    h, logits = h[:, -1], logits[:, -1]
    ent = prover.entropy(prover.mask(logits.detach()))
    for k in range(1, prover.latent_steps + 1):
        if k > 1 and (k - 1) % TBPTT == 0:
            h, logits = h.detach(), logits.detach()
        prev_h, prev_ent = h, ent
        prover.hyper.update(h)  # as in generation: the thought generates new weights before its own pass
        h, logits = prover.step(prover.latent(h, logits)[:, None], cache)
        h, logits = h[:, -1], logits[:, -1]
        ent = prover.entropy(prover.mask(logits.detach()))
        if prover.halted(k, prover.motion(h.detach(), prev_h.detach()).item(), abs(ent - prev_ent).item()):
            break
    return prover.model.get_decoder()(inputs_embeds=prover.embed(eot), past_key_values=cache,
                                      use_cache=True).last_hidden_state


def latent_loss(prover, prompt_embeds, comp, cuts, backward=True, scale=1.0, chunk=64):
    """Mean CE over completion tokens with a latent block inserted before each cut. Backpropagates window
    by window (see the module docstring) and returns the loss value; backward=False only scores (ablate.py)."""
    cache, total, n = DynamicCache(), 0.0, comp.shape[1]
    head = prover.model.get_output_embeddings()
    with torch.set_grad_enabled(prompt_embeds.requires_grad):
        pending_h = prover.model.get_decoder()(inputs_embeds=prompt_embeds, past_key_values=cache,
                                               use_cache=True).last_hidden_state[:, -1:]
    bounds = [0, *cuts, n]

    def ce_chunk(x, y):
        return F.cross_entropy(head(x).float(), y, reduction='sum')

    for start, end in zip(bounds, bounds[1:]):
        if start:
            pending_h = think(prover, cache)
        h = prover.model.get_decoder()(inputs_embeds=prover.embed(comp[:, start:end]), past_key_values=cache,
                                       use_cache=True).last_hidden_state
        h_pred = torch.cat([pending_h, h[:, :-1]], 1)[0]
        targets = comp[0, start:end]
        parts = [checkpoint(ce_chunk, h_pred[i:i + chunk], targets[i:i + chunk], use_reentrant=False)
                 if backward and torch.is_grad_enabled() else ce_chunk(h_pred[i:i + chunk], targets[i:i + chunk])
                 for i in range(0, len(targets), chunk)]
        seg_loss = sum(parts) / n
        if backward:
            (seg_loss * scale).backward()
        total += seg_loss.item()
        for layer in cache.layers:
            layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
        if prover.hyper.weights is not None:
            prover.hyper.weights = [(A.detach(), B.detach()) for A, B in prover.hyper.weights]
    return total


def lr_scale(step, total, warmup):
    """Linear warmup from 1/warmup to 1, then cosine decay to 0.1."""
    if total <= 1:
        return 1.0
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train(prover, rows, out, epochs=1, lr=2e-4, max_len=768, max_blocks=4, trigger_quantile=0.98,
          grad_accum=4, lora_lr=None, seed=0, latent_only=False, log=print):
    if grad_accum < 1:
        raise ValueError('grad_accum must be >= 1')
    # The latent trigger is set from the data and saved with the adapter: the model is rarely unsure on its own
    # proofs, and a fixed 2.2 nats put a latent block in 1 of 46 training steps (latent parts barely trained).
    per_row = [completion_entropy(prover, *encode(prover, row, max_len))[1:].float() for row in rows]
    ents = torch.cat(per_row)
    prover.entropy_threshold = torch.quantile(ents, trigger_quantile).item()
    log(f'entropy threshold {prover.entropy_threshold:.3f} nats (quantile {trigger_quantile} of {len(ents)} tokens)')
    if latent_only:  # a proof the model never hesitates on has no latent block: it trains only LoRA
        rows = [row for row, e in zip(rows, per_row) if len(e) and e.max() > prover.entropy_threshold]
        log(f'latent-only: kept {len(rows)} of {len(per_row)} rows with a token above the trigger')
        if not rows:
            raise ValueError('no training row reaches the latent trigger')
    prover.model = get_peft_model(prover.model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    if lora_lr is None:
        lora_lr = lr * 0.25
    lora_params = [p for n, p in prover.named_parameters() if p.requires_grad and 'lora_' in n]
    new_params = [p for n, p in prover.named_parameters() if p.requires_grad and 'lora_' not in n]
    params = lora_params + new_params  # LoRA + latent parts + hypernetwork
    groups = ([{'params': lora_params, 'lr': lora_lr, 'base_lr': lora_lr}] if lora_params else []) + \
             ([{'params': new_params, 'lr': lr, 'base_lr': lr}] if new_params else [])
    # 8-bit optimizer states on GPU: fp32 AdamW states for ~88M parameters (~0.7 GB) do not fit beside a 7B step
    opt = (bnb.optim.AdamW8bit if params[0].is_cuda else torch.optim.AdamW)(groups, weight_decay=0.0)
    rng = random.Random(seed)
    total_opt_steps = max(1, epochs * math.ceil(len(rows) / grad_accum))
    warmup = max(1, total_opt_steps // 10) if total_opt_steps > 1 else 0
    opt_step = 0
    with checkpoint_mlps(prover.model):
        prover.train()
        opt.zero_grad(set_to_none=True)
        for epoch in range(epochs):
            order = list(rows)
            rng.shuffle(order)
            for start in range(0, len(order), grad_accum):
                batch = order[start:start + grad_accum]
                for idx, row in enumerate(batch):
                    prover.hyper.reset()  # every sequence starts from the base weights
                    embeds, comp = encode(prover, row, max_len)
                    cuts = cut_points(prover, embeds.detach(), comp, max_blocks)
                    loss = latent_loss(prover, embeds, comp, cuts, scale=1.0 / len(batch))  # gradients accumulated inside
                    log(f'epoch {epoch} step {start + idx} loss {loss:.4f} latent blocks {len(cuts)}')
                scale = lr_scale(opt_step, total_opt_steps, warmup)
                for g in opt.param_groups:
                    g['lr'] = g['base_lr'] * scale
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
    prover.hyper.reset()
    prover.eval()
    Path(out).mkdir(parents=True, exist_ok=True)
    prover.model.save_pretrained(out)
    torch.save(prover.latent_state(), Path(out) / 'latent.pt')
    return params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=str(TRACES))
    model_arguments(ap)
    ap.add_argument('--out', default='bridge_ckpt')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--lora-lr', type=float, default=None)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-len', type=int, default=768)
    ap.add_argument('--latent-only', action='store_true',
                    help='train only on rows with at least one token above the latent trigger')
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.data) if line.strip()]
    prover = HybridLatentProver.from_pretrained(args.model)
    train(prover, rows, args.out, args.epochs, args.lr, args.max_len,
          grad_accum=args.grad_accum, lora_lr=args.lora_lr, seed=args.seed, latent_only=args.latent_only)
    vram = f'; peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB' if torch.cuda.is_available() else ''
    print(f'saved to {args.out}{vram}')


if __name__ == '__main__':
    main()
