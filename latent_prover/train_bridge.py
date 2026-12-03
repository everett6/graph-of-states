"""QLoRA training of everything the prover adds to the LM, within 12 GB: the latent bridge, the
hypernetwork, the <bot>/<eot> embeddings, the context compressor (memory slots + projection), the looped block's gate
and injection (if attached) and rank-16 LoRA adapters.

Traces are JSONL rows {"prompt", "completion"} plus, from main.py, {"prompt_ctx", "context"}. Latent
blocks `<bot> [latents] <eot>` are inserted before the completion positions where the model's next-token
entropy exceeds the threshold (the inference rule), each block's length follows the inference stop rule,
the loss is next-token CE on the completion, and the latent chain is truncated every 2 steps (TBPTT: the
recurrent hidden state is detached). Each window (a latent block and the completion segment after it) is
backpropagated on its own and the KV cache is then detached (Transformer-XL style): every step keeps its own
copy of the cache for the backward pass, about 0.5 MB per token per step on a 7B model, so a whole sequence
with its latent blocks does not fit in 12 GB. The prompt is fixed context (no gradient) unless it carries
compressed context. With --compress-context, rows that have context are trained with their context
compressed into vectors.
Uses PEFT (Unsloth is not required).
"""
import argparse
import json
import random
from pathlib import Path

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model
from transformers import DynamicCache

from latent_model import HybridLatentProver, repo_module
from main import TRACES, model_arguments

TBPTT = 2  # latent steps between detaches


def encode(prover, row, max_len, compress=False):
    """(prompt embeddings (1, P, D), completion ids (1, C)). `prompt` is the exact model input text
    (main.py writes it already chat-formatted)."""
    tok, dev = prover.tok, prover.special.device
    c = tok(row['completion'], add_special_tokens=False).input_ids[:max_len - 1] + [tok.eos_token_id]
    if compress and row.get('context') is not None:
        embeds = prover.prompt_embeds(row['prompt_ctx'], row['context'])
    else:
        p, room = tok(row['prompt'], add_special_tokens=False).input_ids, max(2, max_len - len(c))
        if len(p) > room:  # shortcut: cuts the middle (lemmas, feedback) to keep the statement and instructions
            p = p[:room // 3] + p[len(p) - (room - room // 3):]
        embeds = prover.embed(torch.tensor([p], device=dev)).detach()  # nothing trainable in plain text
    return embeds, torch.tensor([c], device=dev)


def completion_entropy(prover, prompt_embeds, comp):
    """Masked next-token entropy at each completion position (entry t is the prediction of comp[t])."""
    with torch.no_grad():
        h, _ = prover.step(torch.cat([prompt_embeds, prover.embed(comp)], 1), DynamicCache(), all_logits=True)
        n = prompt_embeds.shape[1]
        return prover.entropy(prover.mask(prover.model.get_output_embeddings()(h[:, n - 1:-1])[0]))


def cut_points(prover, prompt_embeds, comp, max_blocks):
    """Completion indices t >= 1 whose prediction is high-entropy, highest first (at most max_blocks)."""
    ent = completion_entropy(prover, prompt_embeds, comp)
    cands = [(e, t) for t, e in enumerate(ent.tolist()) if t >= 1 and e > prover.entropy_threshold]
    return sorted(t for _, t in sorted(cands, reverse=True)[:max_blocks])


def think(prover, cache):
    """<bot>, latent steps until the inference stop rule fires, <eot>. Returns the <eot> logits (1, 1, V)."""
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
    return prover.step(prover.embed(eot), cache)[1]


def latent_loss(prover, prompt_embeds, comp, cuts, backward=True):
    """Mean CE over completion tokens with a latent block inserted before each cut. Backpropagates window
    by window (see the module docstring) and returns the loss value; backward=False only scores (ablate.py)."""
    cache, total, n = DynamicCache(), 0.0, comp.shape[1]
    with torch.set_grad_enabled(prompt_embeds.requires_grad):
        _, pending = prover.step(prompt_embeds, cache)  # predicts comp[0]
    bounds = [0, *cuts, n]
    for start, end in zip(bounds, bounds[1:]):
        if start:
            pending = think(prover, cache)
        _, logits = prover.step(prover.embed(comp[:, start:end]), cache, all_logits=True)
        pred = torch.cat([pending, logits[:, :-1]], 1)  # predictions of comp[start:end]
        loss = torch.nn.functional.cross_entropy(pred[0].float(), comp[0, start:end], reduction='sum') / n
        if backward:
            loss.backward()
        total += loss.item()
        for layer in cache.layers:
            layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
        if prover.hyper.weights is not None:
            prover.hyper.weights = [(A.detach(), B.detach()) for A, B in prover.hyper.weights]
    return total


def train(prover, rows, out, epochs=1, lr=2e-4, max_len=768, max_blocks=4, compress=False, trigger_quantile=0.98,
          log=print):
    # The latent trigger is set from the data and saved with the adapter: the model is rarely unsure on its own
    # proofs, and a fixed 2.2 nats put a latent block in 1 of 46 training steps (latent parts barely trained).
    ents = torch.cat([completion_entropy(prover, *encode(prover, row, max_len, compress))[1:].float() for row in rows])
    prover.entropy_threshold = torch.quantile(ents, trigger_quantile).item()
    log(f'entropy threshold {prover.entropy_threshold:.3f} nats (quantile {trigger_quantile} of {len(ents)} tokens)')
    prover.model = get_peft_model(prover.model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    loop = getattr(prover.model.get_decoder(), 'recurrence', None)
    if loop is not None:
        loop.requires_grad_(True)  # PEFT froze it with the base model
    params = [p for p in prover.parameters() if p.requires_grad]  # LoRA + latent parts + hypernetwork + loop
    # 8-bit optimizer states on GPU: fp32 AdamW states for 122M parameters (~1 GB) do not fit beside a 7B step
    opt = (bnb.optim.AdamW8bit if params[0].is_cuda else torch.optim.AdamW)(params, lr=lr, weight_decay=0.0)
    prover.train()
    for epoch in range(epochs):
        random.shuffle(rows)
        for step, row in enumerate(rows):
            prover.hyper.reset()  # every sequence starts from the base weights
            embeds, comp = encode(prover, row, max_len, compress)
            cuts = cut_points(prover, embeds.detach(), comp, max_blocks)
            loss = latent_loss(prover, embeds, comp, cuts)  # gradients accumulated inside
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            log(f'epoch {epoch} step {step} loss {loss:.4f} latent blocks {len(cuts)}')
    Path(out).mkdir(parents=True, exist_ok=True)
    prover.model.save_pretrained(out)
    torch.save(prover.latent_state(), Path(out) / 'latent.pt')
    if loop is not None:
        repo_module('gos_recurrent').save_recurrence(prover.model, out)
    return params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=str(TRACES))
    model_arguments(ap)
    ap.add_argument('--out', default='bridge_ckpt')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--max-len', type=int, default=768)
    ap.add_argument('--compress-context', action='store_true', help='train with context compressed into vectors')
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.data) if line.strip()]
    prover = HybridLatentProver.from_pretrained(args.model, loop=args.loop)
    train(prover, rows, args.out, args.epochs, args.lr, args.max_len, compress=args.compress_context)
    print(f'saved to {args.out}; peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')


if __name__ == '__main__':
    main()
