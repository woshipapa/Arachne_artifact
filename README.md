# Arachne: Orchestrating Cascades for Efficient Text-to-Video Model Training

[![Project Page](https://img.shields.io/badge/Project_Page-Arachne-d97224)](https://ai-infra-team.github.io/Arachne-Page/)
[![Paper DOI](https://img.shields.io/badge/SC_'26_Paper-10.1109%2FSC51908.2026.00050-1e3a5f)](https://doi.ieeecomputersociety.org/10.1109/SC51908.2026.00050)
[![Artifact DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21783192.svg)](https://doi.org/10.5281/zenodo.21783192)

Official artifact repository for **Arachne: Orchestrating Cascades for Efficient Text-to-Video Model Training** (*SC '26*).

- **Project Page**: [https://ai-infra-team.github.io/Arachne-Page/](https://ai-infra-team.github.io/Arachne-Page/)
- **SC '26 Paper (IEEE DOI)**: [10.1109/SC51908.2026.00050](https://doi.ieeecomputersociety.org/10.1109/SC51908.2026.00050)
- **Zenodo Artifact Archive**: [10.5281/zenodo.21783192](https://doi.org/10.5281/zenodo.21783192)
- **DeepSpeed Baseline Release**: [10.5281/zenodo.21783264](https://doi.org/10.5281/zenodo.21783264) ([GitHub tag](https://github.com/woshipapa/Arachne_artifact/tree/deepspeed-baseline-v1.0.0))

## Scope
- Core source code for cascade-level spatio-temporal scheduling, runtime communication, and distributed training execution
- Launch scripts and pre-generated execution plans (`16`–`64` H100 GPUs) for end-to-end reproduction
- Pinned configuration, cost models, and runtime dependencies

## Notes
- Paths in real-data configs use placeholder-style locations (`<DATA_ROOT>`, `<MODEL_ROOT>`, `<CKPT_ROOT>`); simulated workload traces (`USE_FAKE_BATCH=1`) run out of the box without raw video datasets.
- `vast/` and `teleai_data_tool/` are vendored subsets of internal dependencies required to import and run the training pipeline. All Python dependencies are pinned in `requirements.txt` and installed automatically by `setup_pyenv.sh`.
- `setup_pyenv.sh` also copies custom VAE model files from `megatron/core/models/vae/` into the installed `diffusers` package (`diffusers/models/autoencoders/`) — this patch step is required and is applied automatically on first run.

## Entry
- Main launcher script: `start_many.sh` (multi-node training).
- **Setup & run guide: see [`SETUP_AND_RUN.md`](SETUP_AND_RUN.md)** for step-by-step
  environment preparation, verification, and troubleshooting on the target image.

## Single-machine testing
Two lightweight scripts are provided to verify the environment and that the
pipeline reaches the training loop on a single machine:

- **`python check_env.py`** — dependency / import self-check. Verifies that all
  Python dependencies and the vendored `vast` / `teleai_data_tool` packages are
  installed and importable, layer by layer. **Works without a GPU** (the
  GPU-only `transformer_engine` layer is reported separately and skipped when no
  driver is present). Run this first to confirm the environment is set up.

- **`bash run_single_node_test.sh`** — single-node training smoke test. Runs the
  real training entry (`run_unified_many.sh` → `pretrain_hunyuanvideo.py`) on
  **one machine only** (no multi-node rendezvous), with fake batches
  (`USE_FAKE_BATCH=1`) and a handful of iterations (`TRAIN_ITERS=3`), then exits
  cleanly. Seeing per-iteration training logs confirms the environment and the
  full code path are working. Requires at least 1 GPU. GPU count / parallelism /
  iterations are overridable via `CUDA_VISIBLE_DEVICES`, `TP`, `CP`,
  `TRAIN_ITERS`, `GBS`.

These test hooks are non-invasive: `run_unified_many.sh` respects a pre-set
`CUDA_VISIBLE_DEVICES` and a `TRAIN_ITERS` override (both default to the
original values, so multi-node training behavior is unchanged).

## Citation

If you find Arachne useful in your research or systems, please cite our SC '26 paper:

```bibtex
@inproceedings{yu2026arachne,
  title     = {Arachne: Orchestrating Cascades for Efficient
               Text-to-Video Model Training},
  author    = {Yu, Peng and Fan, Yuankai and Qiu, Yang and Li, Tian
               and Chen, Bihuan and Chen, Yin and Weng, Qizhen},
  booktitle = {Proc. Int. Conf. for High Performance Computing,
               Networking, Storage and Analysis (SC '26)},
  doi       = {10.1109/SC51908.2026.00050},
  year      = {2026}
}
```
