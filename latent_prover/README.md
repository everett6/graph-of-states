# Hybrid Latent-Token Theorem Prover (RTX 5070, 12 GB)

A prototype prover around `deepseek-ai/DeepSeek-Prover-V2-7B` (4-bit NF4, bf16 compute). While decoding, it
measures the entropy of every next-token distribution. When the entropy is high, it thinks in hidden-state
space (`<bot>` + latent steps + `<eot>`) until its state settles, then writes the next token. A search over a
graph of proof states, biased toward states it has not seen, decides what to prove next. Candidates are checked
with SymPy on small cases and then compiled by Lean 4 against Mathlib. Inside the latent loop, a hypernetwork generates new weights
for a few of the model's own layers from each latent thought, and latent thoughts are steered away from those
of earlier failed attempts (novelty search).

| File | Role |
|---|---|
| `latent_model.py` | `HybridLatentProver`: 4-bit loading, latent bridge, hypernetwork, entropy-triggered latent decoding with adaptive length, exploration noise and latent novelty search, `<sympy>` tool calls, VRAM-aware batching |
| `search.py` | Graph of proof states with a count-based novelty bonus; Lean goal state → theorem statement |
| `verifier.py` | Lean 4 + Mathlib check: a persistent `lean --server` that loads Mathlib once, else `lake env lean --stdin --json` (both sandboxed) |
| `tools.py` | Sandboxed `<sympy>` execution; finite counterexample check (n = 1..5) for simple Lean conjectures |
| `library.py` | BM25 over `discovered_lemmas.lean`, and `CaseMemory`: verified proofs from earlier runs, the two closest go into the prompt as solved analogs |
| `main.py` | Search loop: pick goals → retrieve → candidates → finite check → Lean → grow the graph, save lemmas, feed errors back |
| `evaluate.py` | Pass rate on a Lean task file (e.g. `../data/lean/minif2f-test.jsonl`), fresh lemma library per problem, resumable; verified proofs become training traces |
| `conjecture.py` | The prover poses its own theorems from two remembered ones, Lean screens them (ill-formed, trivial or already in Mathlib, refuted, duplicate), survivors go to the search; proofs become lemmas, seeds and traces |
| `ablate.py` | Held-out loss with latent off, latent without the hypernetwork, both on, and both on with random thoughts (same weights, same tokens): do they help, and is it what the thoughts say? |
| `train_bridge.py` | QLoRA (PEFT): trains the bridge, the hypernetwork, `<bot>/<eot>` and rank-16 LoRA, with TBPTT every 2 latent steps |
| `test_prover.py` | Dry-run tests (CPU tiny model, Lean, GPU) |

## Setup (Ubuntu 22.04/24.04 or WSL2)

WSL2: install the NVIDIA Windows driver with WSL support, and do not install a Linux GPU driver inside WSL.
`nvidia-smi` must work inside WSL before you continue.

```bash
sudo apt-get update && sudo apt-get install -y git curl build-essential bubblewrap python3-venv
```

Install Lean 4 with elan:

```bash
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh -s -- -y --default-toolchain none
```

```bash
source ~/.elan/env
```

Create a Mathlib project and download the prebuilt Mathlib build (about 5 GB):

```bash
lake +leanprover-community/mathlib4:lean-toolchain new lean_env math
```

```bash
cd lean_env && lake exe cache get && lake build && cd ..
```

```bash
export LEAN_PROJECT=$PWD/lean_env
```

Inside this repository, `LEAN_PROJECT` defaults to `../lean_env`, which already exists. If `lake` is not in
`~/.elan/bin`, set `LAKE=/path/to/lake`.

Set up Python:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Download the model (about 14 GB):

```bash
hf download deepseek-ai/DeepSeek-Prover-V2-7B
```

## Use

```bash
python main.py "theorem add_comm_test (a b : Nat) : a + b = b + a" --rounds 4
```

Each verified proof is added to `discovered_lemmas.lean` as `Discovered.<name>`, together with every `have`
subgoal that compiled on its own. Discovered lemmas are retrieved like Mathlib lemmas and are placed before
every later Lean check. Verified proofs are also written to `traces.jsonl` for training:

```bash
python train_bridge.py --data traces.jsonl --out bridge_ckpt
```

```bash
python main.py "theorem foo ..." --adapter bridge_ckpt
```

Benchmark, with latent thinking on and off (`--entropy-threshold 1e9` turns it off):

```bash
python evaluate.py --data ../data/lean/minif2f-test.jsonl --out minif2f_on.jsonl --traces traces.jsonl --rounds 2
```

The proofs it verifies are the model's own, which is the safest training data: SFT on proofs in another style
can teach the model that style instead. Training on them and evaluating again is one round of expert
iteration, the loop that improved DeepSeek-Prover and Goedel-Prover. Collect the traces on training problems
(`../data/train/lean/lean-workbook-v1.jsonl`, already screened against miniF2F), never on the benchmark you
report. `pipeline.sh` runs one round: collect, hold out every fifth problem's proofs, train, run the
held-out ablation, let the trained prover pose and prove conjectures, then miniF2F-test with and without the
adapter. The comparison with and without the adapter cannot tell latent reasoning apart from plain fine-tuning
(the adapter also holds rank-16 LoRA), so `ablate.py` is the test of whether the latent parts work:

```bash
python ablate.py --adapter runs/ckpt-lw --data runs/lw-heldout.jsonl
```

New theorems instead of known ones (seeds must be training problems: proofs of conjectures become training data):

```bash
python conjecture.py --seeds ../data/train/lean/lean-workbook-v1.jsonl --out conjectures.jsonl --rounds 20
```
`data/` is not in git: `../scripts/build_lean_tasks.py` builds the miniF2F file and
`../scripts/build_lean_train.py` the Lean Workbook one.

## Tests

```bash
pytest -q test_prover.py
```

The CPU tests use a tiny random Llama. Its near-uniform logits always exceed the entropy threshold, so the test
checks the exact `<bot> L L L <eot>` pattern, adaptive episode lengths at both bounds, per-candidate latent
noise, KV-cache consistency against a full pass, that the hypernetwork starts as the base model and rewrites each row's weights alone, that novelty search
moves latents away from earlier thoughts, goal-state parsing, graph scoring, a search
that proves the root through a stuck state, mid-generation `<sympy>`, the finite checker, retrieval, and one
training step of every added part. The Lean test compiles `add_comm_test`. The GPU test turns every part on
and runs only if the model is already downloaded. To try another local prover:

```bash
PROVER_MODEL=Goedel-LM/Goedel-Prover-V2-8B pytest -q -s test_prover.py -k gpu
```

## How the pieces work

- **Solved analogs (`library.CaseMemory`).** `evaluate.py --cases <traces.jsonl>` shows each prompt the two
  verified proofs whose statements are closest to the goal (BM25), as worked examples: people solve a new
  problem by recalling a solved one of the same form (Gick & Holyoak 1980). Use training traces only, never
  benchmark traces. This replaced ten retrieved Mathlib signatures: on our verified proofs those recalled 6 of
  the 232 Mathlib names the proofs use, because hypothesis names like `h₀ h₁` matched unrelated lemmas; two
  analogs from 84 Lean Workbook proofs contained 24% of the names a miniF2F proof uses (two random proofs: 12%).
  Whether that raises the pass rate is not measured yet.
- **Hindsight traces.** A subgoal that Lean verifies inside another goal's attempt is written to the traces
  too (`"hindsight": true`), under the prompt a direct attempt at it would get. Failed problems then still
  give training data for the subgoals they solved (hindsight relabelling, Andrychowicz et al. 2017).
- **Repair (APOLLO, Ospanov et al. 2025).** Every new goal (the root, each `have`, each stuck state) is
  also tried once with standard closing tactics (`main.AUTO`: linarith, nlinarith, omega, norm_num,
  positivity, ring, simp_all, grind, plus nlinarith with `sq_nonneg` hints on real variables). They are what
  closes `have`s in our own verified proofs. Each tactic is its own declaration, so Lean elaborates them in
  parallel and a heartbeat timeout in one cannot stop the rest (`first | ...` does not catch it). A failed
  attempt with a `have` now proved is checked again with each proved `have` closed by
  `apply Discovered.<lemma> <;> assumption`. APOLLO reports 63.1% → 75.0% on miniF2F-test for a 7B prover from
  isolating, auto-solving and re-querying sub-lemmas; our gain is measured by the queued A/B arm D.
  Automation-only proofs are not written to the traces (they are not the model's proofs).
- **Lean header.** Every check runs under `set_option maxHeartbeats 400000`, the miniF2F/DeepSeek-Prover
  header's limit (Lean's default is 200000). Round logs count samples cut off at `max_new_tokens`.
- **Latent loop.** Every row of a batch uses exactly one KV-cache position per step: a sampled token, a forced
  token (`<eot>` or tool output), or a latent vector `LatentBridge(h)`. The 4 candidates therefore share one cache
  with no padding. The token after `<eot>` is always sampled, which prevents back-to-back episodes. There are at
  most 8 episodes per sequence. `<bot>/<eot>` are masked out of sampling.
- **Adaptive latent length.** An episode stops when the hidden state's relative change is below 0.05 and the
  entropy changed by less than 0.1 nats since the previous latent step, after at least 1
  and at most 3 steps (the stop rule never fired on the untrained bridge in the GPU test, so for now
  episodes run all 3). Training uses the same discrete rule. `latent_noise` adds Gaussian noise (relative to the
  latent's std) at inference, so the candidates of one batch follow different latent trajectories.
- **LatentBridge.** Output `soft + gate * (x + MLP(x))`, with `x = RMSNorm(h)`. `soft` is the soft token: the
  input embeddings weighted by the model's next-token probabilities, from Soft Thinking
  ([Zhang et al. 2025](https://arxiv.org/abs/2505.15778)). The gate starts at zero, so an untrained latent is a
  soft token. Soft tokens stay on the embedding manifold. A raw hidden state fed back as input does not, and
  HRPO ([Yue et al. 2025](https://arxiv.org/abs/2505.18454)) found that this direct feedback fails, so it gates
  hidden-state features in from zero. The first version fed the normalised hidden state, as Coconut does.
  `<bot>/<eot>` embeddings sit outside the frozen embedding matrix, so training them needs no optimizer state
  for the whole vocabulary.
- **Hypernetwork (`HyperNetwork`).** A dynamic hypernetwork ([Ha et al. 2016](https://arxiv.org/abs/1609.09106))
  inside the latent loop: the model rewrites some of its own weights while it thinks. Each latent thought `h`
  becomes a 64-number code `tanh(trunk(RMSNorm(h)))`. Per target projection, two heads turn that code into whole
  rank-8 weight matrices `A (8 × in)` and `B (out × 8)`, and the projection computes `W x + B A x`. The targets
  are attention `o_proj` of every 4th layer in the top half (layers 15, 19, 23 and 27 of DeepSeek-Prover-V2-7B).
  Generating the factors themselves follows LoRA-generating hypernetworks
  ([Text-to-LoRA](https://proceedings.mlr.press/v267/charakorn25a.html), [SHINE](https://arxiv.org/abs/2602.06358)).
  Rewriting weights while the model runs follows fast-weight / self-modifying networks
  ([Irie et al. 2022](https://proceedings.mlr.press/v162/irie22b.html)).
  - **Per candidate.** Each candidate gets its own weights, regenerated at every thought and kept until its next
    thought. Every sequence starts from the base weights, and nothing is written back to disk.
  - **Starts as the base model.** The `B` head starts at zero, so an untrained hypernetwork is exactly the base
    model (tested).
  - **Applied through forward hooks.** It therefore reaches the frozen 4-bit weights under LoRA.
  - **Cost.** About 17 M parameters (68 MB in fp32), trained by `train_bridge.py`.
- **Novel thinking.** Exploration works at four levels:
  1. **Which goal.** The graph's count-based bonus makes unvisited proof states score highest.
  2. **What the prompt says.** A goal's later attempts are shown its failed openings, with
     "Openings already tried for this goal, all failed. Start differently". An attempt already verified at a
     goal is never re-sent to Lean.
  3. **What the model thinks.** With `latent_noise > 0`, every latent gets Gaussian noise, so each candidate
     follows its own trajectory. When the goal was attempted before, every latent is also pushed away from its
     4 nearest thoughts from earlier attempts, by 10% of its norm (`novelty`). That is novelty search
     ([Lehman & Stanley 2011](https://doi.org/10.1162/EVCO_a_00025)) in latent space; earlier thoughts are kept
     per goal, the last 256. Distances are measured after removing the earlier thoughts' mean: DeepSeek's
     hidden states share one dominant direction (raw cosine about 0.95 between any two). Because of that,
     the first version measured no effect on the real model: it picked the least similar of 4 random noise
     draws, and that moves a 4096-dimensional vector almost nowhere in any one direction.
  4. **Which weights.** New thoughts generate new hypernetwork weights.
- **Graph search (`search.py`).** Nodes are goals (`binders : type`); the same state reached twice is one node.
  Children are `have` subgoals and the goal states Lean reports where an attempt got stuck. Each round expands
  the `beam` open nodes with the best score `1/sqrt(visits + times reached) + share of children proved −
  0.15·depth`: new states first, and a parent again once its children are proved (their proofs are saved as
  `Discovered.*` lemmas and listed in the parent's prompt). An attempt already verified at a node is skipped.
- **VRAM.** `generate()` computes the KV-cache bytes per sequence from the model config. It splits the batch so
  that the model plus the cache stays under 9.5 GB (`VRAM_BUDGET`). DeepSeek-Prover-V2-7B uses full multi-head
  attention (about 0.5 MB of KV cache per token), so 4 sequences of 2k positions would not fit alongside the weights.
  Training peaks higher: about 10.6 GB allocated (11.0 GB reserved) for a 1,024-token row with 4 latent blocks.
  Every step keeps its own copy of the KV cache for the backward pass, so `train_bridge.py` backpropagates one latent
  block plus the completion segment after it at a time and then detaches the cache (Transformer-XL style). It also
  keeps the optimizer states in 8 bits.
- **Lean.** All candidates of a round go into one file. `LeanServer` keeps Lean's own language server running
  with `import Mathlib` already elaborated. Each check replaces the text after the import, and Lean reuses the
  header's snapshot, as it does in an editor. It is the same elaborator and kernel; the roughly 60 s Mathlib
  load is skipped, so a check takes about 0.2 s instead of 50-90 s. `textDocument/waitForDiagnostics` says when
  every message is in. Lean starts in `lean_env/.lake`, not next to the lakefile, so its file worker skips
  `lake setup-file`, which tried to rerun a ProofWidgets npm step inside the read-only sandbox. If the server
  fails, or reports an error on the import line, the check falls back to one `lake env lean --stdin --json`
  run (`LEAN_SERVER=0` forces it). A declaration passes only if its
  lines have no errors and the `#print axioms` appended after it lists nothing beyond
  propext/Classical.choice/Quot.sound. This rejects `sorry`, new axioms, and blocks swallowed by a syntax error.
  Model text is only a tactic block under a statement the loop fixes. Metaprogramming commands are rejected,
  and Lean runs under bubblewrap with no network and a read-only filesystem.
- **Finite check.** It covers only one arithmetic comparison over ℕ/ℤ/ℚ/ℝ variables of the theorem. It tests
  hypotheses first, and skips truncated ℕ subtraction, integer division and `x/0`. Anything else is `None` and
  Lean decides.

- **Conjectures (`conjecture.py`).** Built on what is known about how people invent new problems. Ideas
  come from the brain's default network generating freely while the executive network evaluates
  ([Beaty et al. 2016](https://sites.harvard.edu/schacter-memory/files/2022/08/1-s2.0-s1364661315002545-main.pdf)): the model samples statements at
  temperature 1 and Lean is the strict judge. Imagining something new recombines details of separate memories
  ([Schacter & Addis 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC2429996)): each prompt pairs a seed with the
  least related of four theorems drawn from memory, the seed pool plus every conjecture proved so far (outputs
  must be usable as inputs, the lesson of Lenat's AM). Each prompt names one of Pólya's moves: generalize,
  specialize, combine, find an analogue, strengthen. People choose tasks whose success rate is changing, not
  mastered or hopeless ones ([Ten et al. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8514490/)), so a move
  is sampled in proportion to the recent change in how often it yields a conjecture the prover then proves
  (learning progress, as in Oudeyer's goal-exploration agents and the "hard but provable" target of
  [Minimo](https://arxiv.org/abs/2407.00695)). The reply starts inside the Lean block (planning in prose first used up the token budget). Lean screens
  every candidate in one run: it must elaborate with every variable declared (`autoImplicit false`); a
  cheap tactic or `exact?` proving it means trivial or already in Mathlib (the
  [LeanConjecturer](https://arxiv.org/abs/2506.22005) novelty test); `plausible` finding a counterexample
  refutes it; a repeat of an earlier statement is dropped. Survivors go to the graph search, and proofs become
  discovered lemmas, seeds and training traces, the conjecture-and-prove loop of
  [STP](https://arxiv.org/abs/2502.00212). "Novel" means new to Mathlib and to this run; nothing checks that a
  conjecture matters.

## Known limits

- None of the new parts is trained yet. The hypernetwork starts as a no-op, but a latent episode is never a no-op. It inserts five positions
  (`<bot>`, 3 latents, `<eot>`) that the model has never seen. Untrained, this measurably damages output: on
  `mul_comm`, both samples with latent thinking on contained stray words or looped tactics, and both samples with
  it off were clean. That held for the soft-token bridge as well. Use `--entropy-threshold 1e9` until an adapter
  is trained. Even then, claim a benefit only from a held-out comparison (pass@k with each part on vs. off).
- The trigger level is calibrated, not fixed. On its own proofs DeepSeek is rarely unsure: with the old fixed
  2.2 nats, 45 of 46 training steps got no latent block, so only LoRA learned and latent episodes would almost
  never fire. `train_bridge.py` now sets the threshold to the 98th percentile of next-token entropy on the
  training proofs (about 2-4 blocks per proof) and saves it with the adapter; every script uses it unless
  `--entropy-threshold` is given. Training length is 768 tokens (all collected proofs fit whole; prompts are
  trimmed in the middle), which keeps a step under the ~10.5 GB the desktop leaves free.
- Goal states are restated from Lean's pretty-printer, which does not always re-parse (coercions, implicit
  arguments). Such nodes fail in Lean and are dropped after 3 visits.
- transformers 5 loads DeepSeek-Prover-V2's tokenizer as a SentencePiece-style tokenizer that drops newlines.
  `load_tokenizer` detects this and uses the `tokenizer.json` pipeline instead.

- TBPTT cuts the recurrent latent chain every 2 steps. The KV cache is detached after each latent block, so a
  completion token's gradient stops at the previous block (Transformer-XL style).
- The prompt is fixed context in training (no gradient into the prompt positions).
- Removed: the looped block and the context compressor, never trained or measured.
- Signature parsing is regex-based. Pattern-matching declarations get truncated signatures, which is fine for retrieval.
- Without bubblewrap, `<sympy>` code runs with CPU and memory limits only.
- RAM: the prover process held about 1.75 GB of ordinary memory, about 190 MB of it the Mathlib signature
  index, now removed; the rest is PyTorch and the CUDA runtime, already compiled code. The model
  weights live on the GPU and Lean is native code, so rewriting Python parts in C++ would save little. The
  out-of-memory risk on this machine comes from everything else running beside it (swap was full).

## Research notes (2026-12)

What the literature says about the choices here, and what is not done yet:

- **Coconut needs a curriculum.** Training continuous thoughts directly is unstable and can collapse. A curriculum
  that replaces text reasoning steps one at a time is what made Coconut work
  ([Hao et al. 2024](https://arxiv.org/abs/2412.06769);
  [Zou et al. 2026](https://arxiv.org/abs/2602.01148) argue it is necessary). Here latent blocks are inserted
  before high-entropy tokens and no text is removed, which is closer to pause tokens. It has no curriculum yet.
- **Soft tokens need randomness.** Plain Soft Thinking behaves much like greedy decoding. Gumbel-softmax noise on
  the mixture helped most ([Stochastic Soft Thinking](https://arxiv.org/abs/2508.03440)). `latent_noise` adds
  Gaussian noise to the latent instead; Gumbel noise on the probabilities is the untried alternative.
- **Compiler feedback.** Feeding Lean errors back for up to 2 rounds adds about 2 points on miniF2F, and
  removing the error text hurts ([Goedel-Prover-V2](https://arxiv.org/abs/2508.03613)). `main.py` feeds back the
  first 3 errors of a failed attempt.
- **A stronger base model.** Goedel-Prover-V2-8B reports 84.6% pass@32 on miniF2F; DeepSeek-Prover-V2-7B reports
  about 75.6% (chain-of-thought mode). It is a Qwen3-8B model with grouped-query attention, so it needs about 0.15 MB
  of KV cache per token against 0.5 MB here. `--model Goedel-LM/Goedel-Prover-V2-8B` should load, since nothing
  here is DeepSeek-specific, but it has not been run.
- **Faster Lean.** Warm workers keyed by import header ([Kimina Lean Server](https://arxiv.org/abs/2504.21230))
  check a proof in about 3.6 s. `LeanServer` gets the same effect from Lean's language server, with nothing
  extra to install.

