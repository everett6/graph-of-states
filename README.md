# Latent Recursive Reconstruction

The GoS LM-head adapter was removed: it measured worse than an MLP head and than the frozen model (see verification/CONTROLLED_RESULTS.md).

## Checks

```sh
python -m pytest -q
```

CUDA checks skip when the process cannot see the GPU.

## Controlled experiments

The offline benchmark harness, verified task rewards, leakage audit, cache profiles, and recovery tests are documented in [docs/CONTROLLED_BENCHMARKS.md](docs/CONTROLLED_BENCHMARKS.md). The trained pilot is a functional check, not evidence of reasoning improvements.
