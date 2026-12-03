"""HybridLatentProver: entropy-triggered `<bot> [latent steps] <eot>` decoding (Coconut-style) around a causal LM.

At every decoding step the Shannon entropy (nats) of the next-token distribution is computed. Above
the threshold, the prover feeds `<bot>`, then feeds bridge(last hidden state) as the next input embedding
(one KV-cache position each) until the stop rule fires: the hidden state stops moving and the entropy
stops changing, or `latent_steps` is reached. Then it feeds `<eot>` and resumes sampling. Each latent step
also lets a hypernetwork generate new low-rank weights for that row from the thought (HyperNetwork); they
stay until the row's next thought. With exploration on, latents are steered away from earlier attempts'. Every row of a
batch consumes exactly one position per step (a sampled token, a forced token or a latent vector), so
batched candidates stay aligned in one KV cache with no padding.

Optional parts:
- looped transformer: `loop=(start, end, passes)` re-runs decoder layers [start, end) with shared weights;
- context vectors: `generate(prompt, context=[...])` compresses context strings into a few vectors.
"""
import importlib
import importlib.util
import json
import math
import os
import re
import sys
from functools import partial
from pathlib import Path

# The KV cache grows by one position per step; without expandable segments the cached-block fragments pushed
# reserved VRAM to 10.6 GB at 7.7 GB allocated on DeepSeek-Prover-V2-7B. Read at the first CUDA allocation.
os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

import torch  # noqa: E402
from torch import nn  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,  # noqa: E402
                          DynamicCache, PreTrainedTokenizerFast)

MODEL_ID = 'deepseek-ai/DeepSeek-Prover-V2-7B'
BOT, EOT = '<bot>', '<eot>'
LATENT = -1  # marker in output ids: "fed bridge(h) here instead of a token"
VRAM_BUDGET = 9.5e9  # bytes; generate() splits the batch so model + KV cache stays under this
SYMPY_BLOCK = re.compile(r'<sympy>(.*?)</sympy>', re.S)
CONTEXT_SLOT = '{{context}}'  # generate(prompt, context=...) puts the compressed context vectors here
REPO = Path(__file__).resolve().parent.parent  # the repository root (gos_recurrent.py)


def repo_module(name):
    if str(REPO) not in sys.path:
        sys.path.append(str(REPO))  # appended, so this package's own modules win on name clashes
    return importlib.import_module(name)


class LatentBridge(nn.Module):
    """(h, soft) -> soft + gate * (x + MLP(x)), x = RMSNorm(h). `soft` is the soft token, the input embeddings
    weighted by the model's next-token probabilities (Soft Thinking, Zhang et al. 2025, +2.5 pass@1 untrained).
    It lies on the embedding manifold; a raw hidden state fed back as input does not, and that fails (HRPO,
    Yue et al. 2025, which also gates hidden-state features in from zero). The gate starts at zero, so an
    untrained bridge is Soft Thinking and training learns how much of the hidden state to add. The norm
    starts at the input-embedding RMS and the MLP's output layer at zero. Without `soft` (the context
    compressor's memory slots predict no token) it returns x + MLP(x), ungated."""

    def __init__(self, hidden, embed_rms=1.0):
        super().__init__()
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        nn.init.constant_(self.norm.weight, embed_rms)
        self.up = nn.Linear(hidden, hidden)
        self.down = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        self.gate = nn.Parameter(torch.zeros(hidden))

    def forward(self, h, soft=None):
        x = self.norm(h)
        x = x + self.down(nn.functional.silu(self.up(x)))
        return x if soft is None else soft + self.gate * x


class HyperNetwork(nn.Module):
    """Dynamic hypernetwork (Ha et al. 2016) inside the latent loop: every latent thought h generates new
    low-rank weights for a few of the model's own projections, so the model rewrites its weights while it
    thinks.

        code = tanh(trunk(RMSNorm(h)))                         (64 numbers per thought)
        A_m = head_A_m(code) -> (r, in) / sqrt(in),   B_m = head_B_m(code) -> (out, r)
        W_m x  ->  W_m x + B_m A_m x                            (for that row, until its next thought)

    Targets: attention o_proj of every 4th layer in the top half. The heads emit whole weight matrices, as
    LoRA-generating hypernetworks do, not a mix of fixed ones. head_B starts at zero and a row has no
    generated weights before its first thought, so an untrained hypernetwork is the base model. Forward hooks
    apply the weights, so they reach the frozen 4-bit layers under PEFT and every pass of a looped block.
    """

    def __init__(self, hidden, targets, rank=8, code=64):
        super().__init__()
        self.rank = rank
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.trunk = nn.Linear(hidden, code)
        self.head_A = nn.ModuleList(nn.Linear(code, rank * m.in_features) for m in targets)
        self.head_B = nn.ModuleList(nn.Linear(code, m.out_features * rank) for m in targets)
        for head in self.head_B:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.weights = None  # per target (A (batch, r, in), B (batch, out, r)) of the running rows; None = off
        for i, m in enumerate(targets):
            m.register_forward_hook(partial(self.add_delta, i))

    def reset(self, batch=0):
        """Base weights for `batch` rows (0: hooks off)."""
        w = self.trunk.weight
        self.weights = [(w.new_zeros(batch, self.rank, a.out_features // self.rank),
                         w.new_zeros(batch, b.out_features // self.rank, self.rank))
                        for a, b in zip(self.head_A, self.head_B)] if batch else None

    def add_delta(self, i, module, args, out):
        if self.weights is None:
            return out
        A, B = self.weights[i]
        return out + (args[0].to(A.dtype) @ A.transpose(1, 2) @ B.transpose(1, 2)).to(out.dtype)

    def update(self, h, rows=None):
        """Thoughts h (k, D) of batch `rows` (default: all k rows) generate those rows' new weights."""
        code = torch.tanh(self.trunk(self.norm(h.to(self.trunk.weight.dtype))))
        if self.weights is None:
            self.reset(len(h))
        idx = torch.arange(len(h), device=h.device) if rows is None else torch.tensor(rows, device=h.device)
        self.weights = [(A.index_copy(0, idx, head_a(code).unflatten(-1, (self.rank, -1)) / math.sqrt(A.shape[-1])),
                         B.index_copy(0, idx, head_b(code).unflatten(-1, (-1, self.rank))))
                        for (A, B), head_a, head_b in zip(self.weights, self.head_A, self.head_B)]


def attach_loop(model, start, end, passes):
    """Looped transformer via the repository's gos_recurrent: decoder layers [start, end) run `passes`
    times with shared weights. Pass 1 is the original computation; each extra pass is
    s <- s + gate * (block(s + inject(e)) - s) with zero-initialised gate and inject, so an untrained loop
    is exactly the base model. Every pass has its own KV-cache slots, so cached decoding stays exact."""
    if getattr(model.config, 'layer_types', None) is None:  # Llama configs have none; all layers are global
        model.config.layer_types = ['full_attention'] * model.config.num_hidden_layers
    return repo_module('gos_recurrent').attach_recurrence(model, start, end, passes)


def load_tokenizer(name):
    """AutoTokenizer, unless it cannot round-trip code. transformers 5 rebuilds DeepSeek-Prover-V2's tokenizer
    as a SentencePiece-style LlamaTokenizer that drops newlines; its tokenizer.json pipeline is correct."""
    tok, probe = AutoTokenizer.from_pretrained(name), 'a\n  b := by'
    if tok.decode(tok(probe, add_special_tokens=False).input_ids) != probe:
        tok = PreTrainedTokenizerFast.from_pretrained(name)
        assert tok.decode(tok(probe, add_special_tokens=False).input_ids) == probe, f'{name}: tokenizer drops text'
    return tok


def sample(logits, temperature, top_p):
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, -1)
    sorted_p, order = probs.sort(-1, descending=True)
    sorted_p[(sorted_p.cumsum(-1) - sorted_p) > top_p] = 0
    return order.gather(-1, torch.multinomial(sorted_p, 1)).squeeze(-1)


class HybridLatentProver(nn.Module):
    def __init__(self, model, tokenizer, entropy_threshold=2.2, latent_steps=3, min_latent_steps=1,
                 halt_motion=0.05, halt_entropy=0.1, max_latent_episodes=8, latent_noise=0.0,
                 novelty=0.1, memory_slots=8, context_chunk=128):
        super().__init__()
        self.model, self.tok = model, tokenizer
        self.entropy_threshold, self.max_latent_episodes = entropy_threshold, max_latent_episodes
        self.latent_steps, self.min_latent_steps = latent_steps, min_latent_steps  # episode length bounds
        self.halt_motion, self.halt_entropy = halt_motion, halt_entropy
        self.latent_noise = latent_noise  # exploration: Gaussian noise on latents, relative to their std
        self.novelty = novelty  # push away from earlier attempts' thoughts, relative to |z| (explore)
        self.context_chunk = context_chunk
        tokenizer.add_tokens([BOT, EOT], special_tokens=True)
        self.bot_id, self.eot_id = tokenizer.convert_tokens_to_ids([BOT, EOT])
        if len(tokenizer) > model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        weight = model.get_input_embeddings().weight
        rows = weight[::16].float()  # a row sample is enough for scale statistics
        dim, rms, dev = weight.shape[1], rows.pow(2).mean().sqrt().item(), weight.device
        self.bridge = LatentBridge(dim, rms).to(dev)
        decoder = model.get_decoder()  # a looped block wraps the layers; hook the originals
        layers = getattr(decoder, '_recurrence_spec', {}).get('base_layers') or list(decoder.layers)
        self.hyper = HyperNetwork(dim, [layer.self_attn.o_proj for layer in layers[len(layers) // 2::4]]).to(dev)
        # Trainable <bot>/<eot> input embeddings kept outside the frozen embedding matrix, so training
        # them needs no optimizer state for the whole vocabulary.
        self.special = nn.Parameter(rows.mean(0) + rows.std(0) * torch.randn(2, dim, device=dev))
        # Context compression: learned memory slots read each context chunk; ctx_proj maps their states
        # onto the embedding scale.
        self.memory = nn.Parameter(rows.mean(0) + rows.std(0) * torch.randn(memory_slots, dim, device=dev))
        self.ctx_proj = LatentBridge(dim, rms).to(dev)
        gen_eos = model.generation_config.eos_token_id if model.generation_config else None
        self.eos = {tokenizer.eos_token_id, *(gen_eos if isinstance(gen_eos, list) else [gen_eos])} - {None}

    @classmethod
    def from_pretrained(cls, name=MODEL_ID, adapter=None, loop=None, **kw):
        """4-bit NF4 weights, bf16 compute, FlashAttention-2 when installed (else SDPA). `adapter` is a
        train_bridge.py output dir (LoRA, latent.pt, optional recurrence.*). `loop=(start, end, passes)`
        attaches a looped block (see attach_loop); a saved loop is restored with `passes` overridable.
        entropy_threshold=None (or absent) uses the adapter's calibrated threshold, else the default."""
        threshold = kw.pop('entropy_threshold', None)
        attn = 'flash_attention_2' if importlib.util.find_spec('flash_attn') else 'sdpa'
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quant, dtype=torch.bfloat16,
                                                     attn_implementation=attn, device_map={'': 0})
        saved = torch.load(Path(adapter) / 'latent.pt', map_location='cpu') if adapter else None
        if adapter and (Path(adapter) / 'recurrence.json').exists():
            spec = json.loads((Path(adapter) / 'recurrence.json').read_text())
            attach_loop(model, spec['start'], spec['end'], loop[2] if loop else spec['passes']).load_state_dict(
                torch.load(Path(adapter) / 'recurrence.pt', map_location='cpu'))
        elif loop:
            attach_loop(model, *loop)
        prover = cls(model.eval(), load_tokenizer(name), **kw)
        if adapter:
            from peft import PeftModel
            prover.model = PeftModel.from_pretrained(prover.model, adapter).eval()
            prover.load_latent_state(saved)
        if threshold is not None:
            prover.entropy_threshold = threshold
        return prover

    def latent_state(self):
        """Everything trainable outside the LM: saved as latent.pt by train_bridge.py."""
        return {'special': self.special.data, 'memory': self.memory.data, 'bridge': self.bridge.state_dict(),
                'ctx_proj': self.ctx_proj.state_dict(), 'hyper': self.hyper.state_dict(),
                'entropy_threshold': self.entropy_threshold}

    def load_latent_state(self, state):
        self.special.data.copy_(state['special'])
        self.memory.data.copy_(state['memory'])
        self.bridge.load_state_dict(state['bridge'])
        self.ctx_proj.load_state_dict(state['ctx_proj'])
        self.hyper.load_state_dict(state['hyper'])
        self.entropy_threshold = float(state.get('entropy_threshold', self.entropy_threshold))

    # ---- primitives shared by generation and training -------------------------------------------
    def embed(self, ids):
        e = self.model.get_input_embeddings()(ids)
        for i, tid in enumerate((self.bot_id, self.eot_id)):
            e = torch.where((ids == tid).unsqueeze(-1), self.special[i].to(e.dtype), e)
        return e

    def latent(self, h, logits):
        """Last hidden state (B, D) and its next-token logits (B, V) -> next input embedding (B, D)."""
        emb, dtype = self.model.get_input_embeddings().weight, self.bridge.norm.weight.dtype
        probs = torch.softmax(self.mask(logits), -1)[..., :emb.shape[0]]
        soft = probs.to(emb.dtype) @ emb[:probs.shape[-1]]
        return self.bridge(h.to(dtype), soft.to(dtype)).to(emb.dtype)

    def explore(self, z, avoid=None):
        """Exploration on latents z (k, D): Gaussian noise of relative size `latent_noise`, so each candidate
        follows its own trajectory. With `avoid` (K, D), the thoughts of earlier attempts at the same goal,
        each latent is also pushed away from its 4 nearest earlier thoughts by `novelty`·|z| (novelty search,
        Lehman & Stanley 2011, in latent space). Distances are taken after removing the earlier thoughts'
        mean, because hidden states share one dominant direction (raw cosine ~0.95 between any two)."""
        z = z + self.latent_noise * z.std(-1, keepdim=True) * torch.randn_like(z)
        if avoid is None or not len(avoid) or not self.novelty:
            return z
        earlier = avoid.to(z.device).float()
        centre = earlier.mean(0)
        unit = nn.functional.normalize
        zc, ec = z.float() - centre, earlier - centre
        nearest = ec[(unit(zc, dim=-1) @ unit(ec, dim=-1).T).topk(min(4, len(ec)), -1).indices].mean(1)
        away = unit(zc - nearest, dim=-1)
        return (z.float() + self.novelty * z.float().norm(dim=-1, keepdim=True) * away).to(z.dtype)

    def step(self, embeds, cache, all_logits=False):
        """Run (B, T, D) embeddings through the decoder, appending to `cache`. Returns final-norm
        hidden states (B, T, D) and logits for the last position (or all positions)."""
        h = self.model.get_decoder()(inputs_embeds=embeds, past_key_values=cache, use_cache=True).last_hidden_state
        return h, self.model.get_output_embeddings()(h if all_logits else h[:, -1:])

    def mask(self, logits):
        """The model never samples <bot>/<eot> or ids beyond the tokenizer (vocab padding)."""
        banned = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        banned[[self.bot_id, self.eot_id]] = True
        banned[len(self.tok):] = True
        return logits.float().masked_fill(banned, float('-inf'))  # out of place: logits may carry gradients

    @staticmethod
    def entropy(logits):
        return torch.special.entr(torch.softmax(logits, -1)).sum(-1)

    @staticmethod
    def motion(h, previous):
        """Relative hidden-state change per row."""
        return (h - previous).float().norm(dim=-1) / previous.float().norm(dim=-1).clamp_min(1e-6)

    def halted(self, steps, motion, entropy_change):
        """Stop rule for a latent episode after `steps` latent inputs (same rule in training)."""
        return steps >= self.latent_steps or (steps >= self.min_latent_steps and motion < self.halt_motion
                                              and entropy_change < self.halt_entropy)

    def compress(self, texts):
        """Context strings -> (n_vectors, D) input embeddings. Every `context_chunk` tokens are read by the
        decoder followed by the learned memory slots; the slots' final hidden states (through ctx_proj)
        replace the chunk, e.g. 128 tokens -> 8 vectors (gist-token / ICAE style). Untrained slots carry
        little information: train with train_bridge.py on traces that include context first."""
        dtype, n = self.model.get_input_embeddings().weight.dtype, len(self.memory)
        ids = [self.tok(t, add_special_tokens=False).input_ids for t in texts]
        vectors = []
        for chunk in (x[i:i + self.context_chunk] for x in ids for i in range(0, len(x), self.context_chunk)):
            e = torch.cat([self.embed(torch.tensor([chunk], device=self.special.device)),
                           self.memory[None].to(dtype)], 1)
            h = self.model.get_decoder()(inputs_embeds=e, use_cache=False).last_hidden_state[0, -n:]
            vectors.append(self.ctx_proj(h.to(self.ctx_proj.norm.weight.dtype)).to(dtype))
        return torch.cat(vectors) if vectors else self.memory.new_zeros(0, self.memory.shape[1], dtype=dtype)

    def prompt_embeds(self, prompt, context=None):
        """(1, T, D) prompt embeddings; with `context`, CONTEXT_SLOT in the prompt becomes compress(context)."""
        def embed_text(text):
            ids = self.tok(text, return_tensors='pt', add_special_tokens=False).input_ids
            return self.embed(ids.to(self.special.device))
        if context is None:
            return embed_text(prompt)
        left, right = prompt.split(CONTEXT_SLOT)
        return torch.cat([embed_text(left), self.compress(context)[None], embed_text(right)], 1)

    # ---- generation -------------------------------------------------------------------------------
    def rows_that_fit(self, n, total_len):
        """How many sequences of `total_len` positions fit beside the model in VRAM_BUDGET."""
        if not torch.cuda.is_available() or self.special.device.type != 'cuda':
            return n
        cfg = self.model.config.get_text_config()
        kv_heads = getattr(cfg, 'num_key_value_heads', None) or cfg.num_attention_heads
        head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
        # num_hidden_layers counts every looped pass: each has its own cache slots
        per_row = 2 * cfg.num_hidden_layers * kv_heads * head_dim * 2 * total_len  # K and V in bf16
        free = VRAM_BUDGET - torch.cuda.memory_allocated() - 1.5e9  # activations, logits, allocator slack
        return max(1, min(n, int(free // per_row)))

    @torch.no_grad()
    def generate(self, prompt, n=1, max_new_tokens=1024, temperature=0.8, top_p=0.95, tool=None, context=None,
                 avoid=None):
        """Sample `n` continuations of `prompt`. `tool(code) -> str` runs each completed <sympy> block and
        its output is fed back as `<result>...</result>`. `context` (list of strings) is compressed into
        vectors at CONTEXT_SLOT. `avoid` (K, D): earlier latent thoughts to steer away from (see explore).
        `max_new_tokens` counts every position (tokens, latents, tool output).
        Returns dicts: text (with <bot><eot> markers), clean (markers and special tokens removed), ids
        (LATENT for latent positions), latent_episodes, latent_lengths, trigger_entropies, thoughts (the
        latents fed, (k, D) on CPU)."""
        self.hyper.reset()  # base weights for the prompt and the context compressor
        embeds = self.prompt_embeds(prompt, context)
        chunk = self.rows_that_fit(n, embeds.shape[1] + max_new_tokens)
        results = []
        while len(results) < n:
            results += self._generate(embeds, min(chunk, n - len(results)), max_new_tokens, temperature, top_p, tool,
                                      avoid)
        return results

    def _generate(self, prompt_embeds, n, max_new_tokens, temperature, top_p, tool, avoid=None):
        cache = DynamicCache()
        h, logits = self.step(prompt_embeds.expand(n, -1, -1), cache)
        h, logits = h[:, -1], logits[:, -1]
        self.hyper.reset(n)
        out, queue, lengths = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]
        episodes, trigger_ent, tool_calls, done = [0] * n, [[] for _ in range(n)], [0] * n, [False] * n
        thinking = [None] * n  # latent inputs fed in the open episode; None outside <bot>...<eot>
        thoughts = [[] for _ in range(n)]
        pad, prev_h, prev_ent = next(iter(self.eos)), h, None
        for _ in range(max_new_tokens):
            logits = self.mask(logits)
            ent, sampled = self.entropy(logits).tolist(), sample(logits, temperature, top_p).tolist()
            motion = self.motion(h, prev_h).tolist() if any(thinking) else None
            items = []
            for r in range(n):
                if done[r]:
                    items.append(pad)
                    continue
                k = thinking[r]
                if k is not None:  # inside an episode: another latent step, or stop with <eot>
                    if k and self.halted(k, motion[r], abs(ent[r] - prev_ent[r])):
                        item, thinking[r] = self.eot_id, None
                        lengths[r].append(k)
                    else:
                        item, thinking[r] = LATENT, k + 1
                elif queue[r]:  # forced tool output
                    item = queue[r].pop(0)
                elif (ent[r] > self.entropy_threshold and episodes[r] < self.max_latent_episodes
                      and not (out[r] and out[r][-1] == self.eot_id)):  # the token right after <eot> is always discrete
                    item, thinking[r] = self.bot_id, 0
                    episodes[r] += 1
                    trigger_ent[r].append(ent[r])
                else:
                    item = sampled[r]
                    done[r] = item in self.eos
                    if tool and not done[r] and '>' in self.tok.decode([item]):
                        text = self.tok.decode([t for t in out[r] + [item] if t != LATENT])
                        if text.count('</sympy>') > tool_calls[r]:
                            tool_calls[r] += 1
                            code = SYMPY_BLOCK.findall(text)[-1]
                            queue[r] = self.tok.encode(f'\n<result>\n{tool(code)}\n</result>\n',
                                                       add_special_tokens=False)
                out[r].append(item)
                items.append(item)
            if all(done):
                break
            tokens = torch.tensor([pad if t == LATENT else t for t in items], device=h.device)
            embeds = self.embed(tokens[:, None])
            latent_rows = [r for r, t in enumerate(items) if t == LATENT]
            if latent_rows:
                self.hyper.update(h[latent_rows], latent_rows)  # new weights before the thought's own pass
                z = self.latent(h[latent_rows], logits[latent_rows])
                if self.latent_noise:  # each candidate explores its own trajectory, away from old ones
                    z = self.explore(z, avoid)
                embeds[latent_rows, 0] = z
                for j, r in enumerate(latent_rows):
                    thoughts[r].append(z[j])
            prev_h, prev_ent = h, ent
            h, logits = self.step(embeds, cache)
            h, logits = h[:, -1], logits[:, -1]
        self.hyper.reset()
        results = []
        for r in range(n):
            kept = [t for t in out[r] if t != LATENT and t not in self.eos]
            results.append({'text': self.tok.decode(kept), 'clean': self.tok.decode(kept, skip_special_tokens=True),
                            'ids': out[r], 'latent_episodes': episodes[r], 'latent_lengths': lengths[r],
                            'trigger_entropies': trigger_ent[r],
                            'thoughts': torch.stack(thoughts[r]).float().cpu() if thoughts[r] else torch.zeros(0, h.shape[-1])})
        return results
