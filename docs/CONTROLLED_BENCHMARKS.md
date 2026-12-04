# Controlled GoS experiments

`benchmark_gos.py` runs a frozen local Gemma text backbone, conventional attention-projection LoRA, and recurrent-depth variants. Every variant starts in a fresh process with the same original weights, seed, source rows, partition, and update budget. Existing training defaults remain unchanged.

## Run and recover

Install the existing `unified` dependencies and the new `benchmark` extra. No models or datasets are downloaded by the harness. The provided configuration points to this machine's existing cached Gemma 12B weights and local Fable files; replace those paths on another machine.

```bash
.venv-training/bin/python benchmark_gos.py \
  --config configs/benchmark-fable-v1.json --output runs/my-controlled-run
# After interruption, use the identical configuration and output directory:
.venv-training/bin/python benchmark_gos.py \
  --config configs/benchmark-fable-v1.json --output runs/my-controlled-run --resume
```

Checkpoints atomically save trainable tensors, AdamW state, step, Python/NumPy/Torch/CUDA RNG states, and configuration/data digests. Recovery rejects different configurations or datasets. This supports recovery within the originally planned step budget; changing that budget requires a new experiment. Load only trusted local PyTorch checkpoints. Frozen weights are referenced, not copied into every checkpoint.

`comparison.json` combines all experiment reports. Each report records software/CUDA/GPU information, source hashes, Git revision and branch, trainable parameter count, training loss, validation likelihood, consumed training sources, generated answers/verdicts, peak allocated and reserved GPU memory, latency, generation throughput, supervised/input training throughput, and cache profiling. `dataset_manifest.json` contains the actual selected examples, grouping assignments, and references. These files stay under ignored `runs/`; keep that directory to reproduce the results. Source snapshots accompany the recorded run.

Conventional LoRA targets `q_proj` and `v_proj`, uses rank 2 by default, and is reported with its own parameter count. It is not claimed to be parameter-matched. Conventional LoRA differentiates through the checkpointed decoder. All trainable variants use the same token objective.

## Local verified suites and rewards

Set `synthetic_tasks` to false and `verified_tasks` to a list of local JSONL paths for substantive experiments. Each row requires `prompt`, `answer` (both strings), and `task_spec`. Optional `source` and `trace_id` preserve grouping. References must pass their verifier before training. Entire verified references must fit the configured sequence budget; they are never silently truncated. Existing pretokenized Fable windows are capped to the configured length and only window zero is selected.

```json
{"prompt":"Return one half as a number.","answer":"0.5","task_spec":{"kind":"math","expected":"1/2","tolerance":"0"}}
{"prompt":"Return a JSON object with count equal to two.","answer":"{\"count\":2}","task_spec":{"kind":"structured","expected":{"count":2},"schema":{"type":"object","required":["count"],"additionalProperties":false,"properties":{"count":{"type":"integer"}}}}}
{"prompt":"Implement solve(x) returning x plus one.","answer":"def solve(x):\n return x+1","task_spec":{"kind":"coding","verifier":"restricted_python","cases":[{"args":[-2],"expected":-1},{"args":[5],"expected":6}]}}
```

Mathematics uses bounded AST arithmetic and exact rational comparison with an explicit tolerance. It does not verify arbitrary symbolic identities or proofs. Structured answers must parse as strict JSON, satisfy an optional schema, and match the typed reference; duplicate keys, nonfinite values, and bool/number substitutions fail. Coding uses the existing isolated Docker unit-test verifier by default (`tests` in `task_spec`). Unavailable execution infrastructure is an unavailable verifier, not a successful answer. The explicit `restricted_python` option interprets a bounded pure-function subset without host `exec` or `eval`; arbitrary Python, loops, calls, imports and I/O are rejected. Passing these finite cases is not a proof of general program correctness.

For the existing TRL trainer set `reward_function` to `verified_rewards:task_verified_reward` and supply `task_spec` in each source row. The unified data path preserves it through GRPO and generated-answer evaluation. Scores are verified success (0/1), never the model's own friction score. No numeric/JSON reference can be inferred safely from arbitrary distilled prose, so source rows need explicit specifications.

## Leakage prevention

The benchmark combines selected local sources before assigning splits. It groups exact normalized prompts, source-scoped trace IDs, and all prompt pairs with normalized word/punctuation 3-gram Jaccard similarity at or above the configured threshold (default 0.8). Shared-shingle indexing finds every pair meeting this metric; connected components prevent transitive leaks. An order-independent representative plus seed hashes whole groups into 80/10/10 buckets in expectation. Small samples need not have exact percentages.

The audit records group counts, detected near-duplicate pairs, partition counts, and cross-split matches. Independently recheck a saved partition with `python scripts/audit_benchmark_manifest.py runs/my-controlled-run/frozen/dataset_manifest.json`; it exits unsuccessfully if any cross-partition lexical/trace match is found. The tests exercise near matches, repeated traces, row-order invariance, and recovery. This guarantees separation only for the selected corpus and defined lexical metric. It does not detect all paraphrases, semantic template overlap, or contamination already present in Gemma pretraining. The original streaming splitter retains its existing behavior and does not acquire a global near-duplicate guarantee; use the audited benchmark path when that guarantee is needed. Exhaustive candidate verification can be quadratic for highly repetitive corpora, so source row limits are deliberate.

## Cache measurements and GRPO

Existing GRPO behavior remains serial generation with no inference cache. `grpo_use_cache: true` opts into the exact, unevicted native Transformers cache.

Native cache and full-context greedy results are measured on the same held-out tasks. `cache_quality.py` also measures teacher-forced top-1 agreement, KL divergence, and maximum logit error for unevicted H2O, evicting H2O, a sliding window, and packed INT4. It reports a native incremental baseline separately: low-precision streaming kernels can differ from full-sequence kernels even before eviction. H2O and INT4 remain approximate inference-only options and are not enabled for GRPO training/scoring. Test tolerances on tiny FP32 models do not certify bitwise equivalence on NF4 12B weights.

Peak GPU values are PyTorch allocator counters, not total device/driver usage. Training timing includes per-step checkpoint serialization and gradient clipping, excludes initial model loading, and counts both full input tokens and supervised target tokens separately. Inference latency covers synchronized generation; tokenization and the initial transfer are outside the timed interval. Cold starts, long contexts, statistical repeated measurements, energy and multimodal inference need separate experiments.

## GGUF exports

The conventional LoRA baseline can additionally be converted by the installed llama.cpp `convert_lora_to_gguf.py` with a native Gemma4 text configuration. That file is a standard **LoRA adapter GGUF**, still requiring a matching full Gemma GGUF.

## Interpretation

The checked configuration is an eight-update, 192-token smoke pilot on local Fable plus generated elementary tasks, with all 11 held-out generated tasks (four math, four coding, three structured) and one seed. It verifies that training, comparison, profiling, recovery and export work on the card. It is not a published coding/math benchmark, not convergence training, and not evidence of reasoning gains. Report the frozen baseline, truncations, sample counts, verification coverage and parameter budgets. For efficacy claims use harder independently sourced suites, larger held-out sets, multiple seeds, equal data/compute budgets, confidence intervals and contamination controls. Never select a checkpoint based on these test outcomes.
