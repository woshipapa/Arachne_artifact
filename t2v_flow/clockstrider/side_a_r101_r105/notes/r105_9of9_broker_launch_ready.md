# R105 · 9/9 multi-broker launch preflight

2026-12-27 · Exploratory CPU engineering check on `ea742b57` plus the files in [r105_checks/SHA256SUMS](r105_checks/SHA256SUMS). No remote jobs or GPU measurements.

## Run from the repository root

```bash
s=papers/atc_clockstrider/scripts
rtx=$s/common/launch_5090_r103_broker_9of9_r105.sh
h100=$s/common/launch_h100_r103_broker_9of9_r105.sh
"$rtx" --dry-run --with-microbench
"$h100" --dry-run --with-microbench
```

Dry run is the default. Both modes verify the pinned nine-file `SHA256SUMS`, every bundle digest, task widths, Native Boost and R103 guarded lock counts. They run `--check` on all 18 blocks and repeat it inside each staged package. Both [16×5090](r105_checks/5090.log) and [8×H100](r105_checks/h100.log) passed 18/18 with multi-broker enabled and Ring fallback disabled. Each arm has 10 warmups and 50 measurements in its plan.

For a future GPU run, choose the command for the available R53 site. Remove `--with-microbench` to omit the separate R104 matched-SP comparison.

```bash
"$rtx" --execute --with-microbench
"$h100" --execute --with-microbench
```

R104 on 5090 and R102 on H100 run CogVideoX-5B → Wan2.1-1.3B → Hunyuan-60L, each at 360p → 720p → 1080p F57, `4arm` then `cl` (`--closed-loop-l2`). Only 5090 CogVideoX 1080p and all three 5090 Hunyuan cells use `--save-on-cpu`.

Resume with the same command. Each block under `r76_arachne_turnkey/{5090,h100}_9of9_r103_broker_live/<cell>/{4arm,cl}/r102-arachne-*/` needs one consistent attempt. The launcher checks `result_r102.json` against the plan hash, device, fingerprint, transport, offload, arms, iteration IDs, FLOPs, vectors and rank records. Every node must return zero in `node_rcs.txt` and show eight unique idle GPUs at 0 MiB in its `post_reset_<node>.csv`. It skips verified blocks, keeps incomplete attempts, and stops on a failed launch or invalid new receipt. The optional benchmark runs last under `r104_ring_vs_ulysses_comparison/{5090,h100}_matched_sp/r105-matched-*/matched_sp.json` and requires R104's measured-pair and loaded-clock reset checks.

## Wan recovery and tests

[The export](r105_checks/export.log) used the original hashed R103 search cache. All three forecasts matched `comparison.json` and `sealed.json` before publication. The six existing 5090 JSONs retained their hashes. For 360p, 720p and 1080p respectively, `l2_sm_mhz` was nonzero on 31, 64 and 35 Native tasks, matching the guarded counts by frequency. Each bundle had `r=1` on 960/960 tasks, `nat_nz=0` and `FLOP_r="1.0000"` in both modes without offload.

```bash
p=$HOME/.venvs/svc/bin/python
export GA_NUM_CORES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$p" -IB "$s/atc47/export_wan_r105.py"  # optional, requires the cache listed in R103 cache.sha256
"$p" -B -m pytest -q -p no:cacheprovider --tb=short "$s/common/test_broker_campaign_r105.py"
shasum -a 256 -c papers/icml27_clockstrider/notes/r105_checks/SHA256SUMS
```

[12 CPU tests passed](r105_checks/pytest.log). Resume and failure tests use synthetic results and mocked site calls. GPU execution, SSH access, remote dependencies and clock resets remain untested here.
