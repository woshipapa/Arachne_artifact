# R103 · Arachne planning and clock control

**CPU decision: proceed to a small paired validation, not a rollout.** Against pure Native, the frozen R103 model forecasts both lower wall time and lower energy in **18/18** cells. All time improvement comes from planning. Adding guarded clocks holds modeled L1 time equal and reduces energy in every cell. This is a selection constraint on the same model, **not evidence of zero hardware regressions**. In fact, open-loop joint execution on the earlier hardware schedules was slower than L1 in **all nine** available four-arm cells. None of those launches ran R103.

The VAE change improves both held-out errors in **11/18** cells, including all three H100 Cog cells. It fails the all-cell accuracy criterion. Across 24 held knots, R100 → R103 VAE time/energy MAPE is **5.010/4.557 → 3.828/4.262%**. The biggest remaining problem is HY 720p on both platforms. Findings below are un-audited CPU analysis of existing evidence.

**Reading the tables.** H = 8×H100; R = 16×RTX 5090. Wan = Wan2.1-1.3B, Cog = CogVideoX-5B, HY = HunyuanVideo-60L. Pairs are time / energy, in %. For performance, negative means less: `100 × (sum arm / sum control − 1)` over source IDs 10–59 after ten warmups. The control is that method's own Native unless indicated. A dash means unavailable, not zero. The [comparison](comparison.json) keeps raw historical totals under `[M]`, CPU estimates, residuals and retrospective clock diagnostics under `[C]`. No hardware was operated here. No validation observation, recorded slowdown or observed gate influenced fitting, placement or planned clocks.

## What changed in the cost model

R100's VAE Boost model delegates to R72. Both the compute and memory columns are constants times the same local voxel count; communication is zero. Within a cell the regression can only fit one intercept and slope. Its power model uses shares of those same terms. This is not a DiT attention problem. The encoder is local and sees `t = ceil(ceil(F/4)/SP)` latent frames per rank. Its early convolutions process `B×t`, but the temporal stride runs only for `t ≥ 3`; the late convolutions then process `B×ceil(t/2)`. Both device factories implement this branch. See `arachne_sparse_d55_r70.py:156`, `arachne_d46_worker.py:169`, `arachne_d46_models.py:96` and `atc48/rtx5090_n16_atc48_step1_profile_costs.py:120`.

R103 uses a convolution-work coordinate with early and late MAC weights, including that conditional layer. The coordinate is a proxy, not a GPU cycle count. It interpolates inclusive ms and J/rank separately between adjacent Boost work points, taking medians for duplicates. Outside the observed range it extends the end point with a bounded, nonnegative slope. The single matching low/Boost pair per operation supplies inverse-clock time elasticity and power elasticity. DiT is deliberately unchanged from R100. The point of the comparison is to test the encoder change, not select a method per test cell.

**What the data support.** A global line misses local shape behavior. For H Cog 1080p F45, the VAE sees four local frames. The neighboring Boost anchors see three and five. Measured time was 1.79011 ms, versus R100 1.96758 and R103 1.87869. The remaining error is real. For H Cog 720p F81 the input is identical in local encoder shape to the F49 SP2 anchor even though the **key and measurement are distinct**. R103 predicts 1.47124 ms for 1.46788 measured, against R100 1.56216 ms. This is mostly reuse of known local shapes, not a claim to predict arbitrary unseen kernels.

Ten of 24 validation keys coincide in work with an allowed training shape. On H, the five such knots improve 3.701/2.845 → 0.428/0.798%; the seven **different-work** knots move 6.441/4.793 → 6.339/5.381%, worse on energy. On R those splits are 2.298/4.538 → 0.697/4.777% and 6.453/5.556 → 5.981/5.248%. No measurement was shared across keys. Energy does not reliably transfer with shape. The split does not isolate kernel selection, memory effects or meter noise as causes.

**Regressions vs R100.** VAE time worsens on H HY 360p and both HY 720p cells. Energy worsens there and on R Wan 720p, R Cog 360p/720p and R HY 1080p. HY 720p mixes B6/F5, B2/F49 and B1/F129 training regimes. Both B1 held points are underpredicted on each device; e.g. R F105 predicts 1.24739 ms against 1.60509. Collapsing batch and time into one work coordinate does not distinguish those regimes. There are too few independent shapes to assign a hardware cause. No post-test fallback or refit.

On the same keys DiT matches R100 by construction. The pure Cog menu slightly worsens DiT energy vs full-menu R100 on H 1080p and R 720p. Against R93, the new DiT fit is not uniformly better either: R Wan 360p and Cog 360p regress in both metrics on the original domain. R Cog 1080p lacks the matching offloaded F45 DiT measurement. The resident row is not a substitute. Its VAE is independently available. See [anchor inspection](training.txt), [work and exposure splits](attribution.txt) and [contrasts](contrasts.txt).

### Held-out steady Boost errors [C] against measured knots

Arithmetic mean of `100 × |prediction / measured − 1|` per held primary-SP knot, not a ratio of pooled durations. Time is inclusive max-rank ms, energy is summed gang J. Frame split: 360p F97; 720p F81 and F105; 1080p F45. SP3 for Cog and SP4 otherwise. Each original-domain comparison has identical training keys. R93 is the inclusive 5090 fit, not an H100 method. R100 on non-Cog cells means its **fit**, not an invented GA run. The pure Cog column refits after dropping SP5, without buying a replacement. Other pure menus already match their original fits. Full precision, keys, separate predictions and gaps are in `[C].heldout`.

| Device | Op | n | R72 | R93 | R100 | R103 |
| --- | --- | --- | --- | --- | --- | --- |
| H | DIT | 12 | 5.487/11.205 | — | 1.099/1.013 | 1.099/1.013 |
| H | VAE | 12 | 5.373/3.972 | — | 5.299/3.982 | 3.876/3.471 |
| R | DIT | 11 | 18.501/46.588 | 3.471/11.082 | 2.088/2.258 | 2.088/2.258 |
| R | VAE | 12 | 4.754/5.331 | 4.754/5.331 | 4.721/5.132 | 3.779/5.052 |
| both | DIT | 23 | 11.711/28.127 | — | 1.572/1.609 | 1.572/1.609 |
| both | VAE | 24 | 5.064/4.651 | — | 5.010/4.557 | 3.828/4.262 |

| DIT | n | R72 | R93 | R100 | R103 same keys | R103 pure Cog |
| --- | --- | --- | --- | --- | --- | --- |
| H Wan 360p | 1 | 6.153/6.624 | — | 1.446/1.394 | 1.446/1.394 | — |
| H Wan 720p | 2 | 5.416/4.606 | — | 0.856/1.720 | 0.856/1.720 | — |
| H Wan 1080p | 1 | 5.752/6.138 | — | 0.384/0.035 | 0.384/0.035 | — |
| H Cog 360p | 1 | 2.483/9.180 | — | 0.497/2.721 | 0.497/2.721 | 0.497/1.838 |
| H Cog 720p | 2 | 5.243/5.470 | — | 0.689/0.836 | 0.689/0.836 | 0.689/0.830 |
| H Cog 1080p | 1 | 3.496/3.541 | — | 1.064/1.067 | 1.064/1.067 | 1.064/1.069 |
| H HY 360p | 1 | 6.631/24.500 | — | 1.685/0.254 | 1.685/0.254 | — |
| H HY 720p | 2 | 6.940/19.330 | — | 2.316/0.489 | 2.316/0.489 | — |
| H HY 1080p | 1 | 6.131/25.661 | — | 0.394/0.597 | 0.394/0.597 | — |
| R Wan 360p | 1 | 9.261/27.385 | 7.638/0.454 | 8.540/1.661 | 8.540/1.661 | — |
| R Wan 720p | 2 | 25.476/61.879 | 1.477/0.761 | 0.136/0.996 | 0.136/0.996 | — |
| R Wan 1080p | 1 | 30.006/58.765 | 2.131/0.461 | 0.934/0.540 | 0.934/0.540 | — |
| R Cog 360p | 1 | 2.356/44.081 | 0.055/1.443 | 2.446/2.457 | 2.446/2.457 | 2.446/0.974 |
| R Cog 720p | 2 | 44.181/72.365 | 1.413/2.136 | 0.559/2.558 | 0.559/2.558 | 0.559/2.662 |
| R Cog 1080p | 0 | — | — | — | — | — |
| R HY 360p | 1 | 8.432/32.894 | 8.432/32.894 | 2.064/4.264 | 2.064/4.264 | — |
| R HY 720p | 2 | 5.204/22.594 | 5.204/22.594 | 3.293/2.539 | 3.293/2.539 | — |
| R HY 1080p | 1 | 3.734/35.668 | 3.734/35.668 | 1.009/3.734 | 1.009/3.734 | — |

| VAE | n | R72 | R93 | R100 | R103 same keys | R103 pure Cog |
| --- | --- | --- | --- | --- | --- | --- |
| H Wan 360p | 1 | 4.927/6.402 | — | 4.927/7.114 | 1.602/3.884 | — |
| H Wan 720p | 2 | 4.653/1.936 | — | 4.653/1.936 | 0.774/0.949 | — |
| H Wan 1080p | 1 | 5.046/2.581 | — | 5.046/2.581 | 0.173/0.454 | — |
| H Cog 360p | 1 | 1.500/4.312 | — | 1.500/4.612 | 1.481/1.116 | 1.481/1.116 |
| H Cog 720p | 2 | 6.120/2.187 | — | 5.674/1.739 | 1.665/1.396 | 1.665/1.396 |
| H Cog 1080p | 1 | 9.914/8.379 | — | 9.914/8.379 | 4.949/3.042 | 4.949/3.042 |
| H HY 360p | 1 | 0.369/2.499 | — | 0.369/2.499 | 1.882/4.200 | — |
| H HY 720p | 2 | 9.726/6.642 | — | 9.726/6.642 | 15.665/11.988 | — |
| H HY 1080p | 1 | 1.727/1.959 | — | 1.727/1.959 | 0.219/0.296 | — |
| R Wan 360p | 1 | 10.953/4.750 | 10.953/4.750 | 9.984/3.932 | 2.282/3.724 | — |
| R Wan 720p | 2 | 1.720/3.491 | 1.720/3.491 | 1.720/3.508 | 1.447/3.691 | — |
| R Wan 1080p | 1 | 2.703/9.342 | 2.703/9.342 | 2.703/9.342 | 0.082/3.653 | — |
| R Cog 360p | 1 | 6.649/2.034 | 6.649/2.034 | 5.524/0.326 | 0.696/4.893 | 0.696/4.893 |
| R Cog 720p | 2 | 1.662/4.548 | 1.662/4.548 | 1.662/4.548 | 0.311/5.408 | 0.311/5.408 |
| R Cog 1080p | 1 | 1.528/8.352 | 1.528/8.352 | 1.528/8.352 | 1.123/1.581 | 1.123/1.581 |
| R HY 360p | 1 | 4.291/3.288 | 4.291/3.288 | 5.609/3.282 | 2.471/1.359 | — |
| R HY 720p | 2 | 12.068/6.862 | 12.068/6.862 | 12.068/6.912 | 17.392/9.971 | — |
| R HY 1080p | 1 | 0.029/6.402 | 0.029/6.402 | 0.409/6.414 | 0.397/7.268 | — |

## Planning and safe clock selection [C]

Each arm uses upstream `scheduler.genetic_algorithm_schedule_v2`, topology enabled, the same eight seeds and the same filtered menu. Native takes the upstream objective minimum from typical Boost-only `DitPredictor` and `VaeSystemPredictor` prices; no energy term, adjusted times, locks, LPT, placement filter or feedback. The `l2_sm_mhz` field exists solely for the executor's **separate L2-only arm**; `target_sm_mhz` remains zero on every Native task. Both arms use the original GA population, generations and final trace conversion. Deterministic fitness calculations use R58 caching on H100 and R93/R82 two-node memoization on RTX. The selector does not change the baseline.

For ClockStrider, R103 prices the GA with the new sparse fit, then scores every distinct trial plus unchanged Native. L1 must not increase predicted time, total J, active J or idle GPU-seconds. The selected placement minimizes guarded energy × time over the surviving seeds. L2 tests gang clocks jointly on the frozen DAG, recomputing dependencies and per-rank serialization after every accepted edit. It uses greedy coordinate search, not an optimality certificate. Ties do not count as wins.

**Guard.** Require a matching Boost warmup key (operation, B, F, W, H, SP) and predicted Boost/locked durations ≥150 ms; R75 still checks the observed minimum at runtime. Each proposed lock pays 15 ms at both boundaries and full-board power for both transitions, even if the writer could hide or skip a switch. For each phase, leave out one Boost key at a time and refit duration without the low pair. Use the median absolute relative error, taking the larger first/steady reserve `u` per op. A locked task consumes `max(Tboost, Tlock) + 30 ms + u × (Tboost + Tlock)` in the admission DAG. The **whole inflated DAG** must finish no later than its Boost version. Uncertainty is a reserve, not billable work. Each lock must also reduce active J after switching. A median LOO residual is not a confidence bound; it cannot capture all contention, power caps, launch skew or unseen combinations.

### Placement and DVFS ablation

R72 (H) / R93 (R) and existing R100 are historical **requested actions rescored** with the original-domain R103 fit and the same transition charges. They may use Ring and do not model runtime rejection. R103 uses the pure-domain fit and a warmup mask; its Native denominator changes for Cog. These are not apples-to-apples hardware speedups. R100 plan absence is explicit. L1 is the selected placement at Boost. Joint is L1 plus planned DVFS, with **no credit for future feedback**. Per-arm sums and controls are in `[C].actions`.

| Cell | R72 or R93 | R100 | L1 | L2 only | Joint | Joint vs L1 | Replanned / 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H Wan 360p | -10.469/-6.353 | — | -8.646/-4.840 | +0.000/-0.732 | -8.646/-5.272 | +0.000/-0.453 | 31 |
| H Wan 720p | -3.935/-1.613 | — | -1.512/-0.353 | +0.000/-1.567 | -1.512/-1.481 | +0.000/-1.132 | 14 |
| H Wan 1080p | -2.320/-1.022 | — | -1.596/-0.618 | +0.000/-0.751 | -1.596/-1.220 | +0.000/-0.606 | 24 |
| H Cog 360p | +1.289/+0.244 | -5.606/-6.802 | -3.597/-1.420 | +0.000/-1.912 | -3.597/-4.036 | +0.000/-2.654 | 17 |
| H Cog 720p | -5.275/-2.983 | -5.004/-6.959 | -0.537/-0.309 | +0.000/-3.607 | -0.537/-4.060 | +0.000/-3.762 | 15 |
| H Cog 1080p | -1.325/-1.193 | -1.733/-3.750 | -0.578/-0.294 | +0.000/-3.718 | -0.578/-3.888 | +0.000/-3.604 | 12 |
| H HY 360p | -8.130/-5.251 | — | -5.835/-1.882 | +0.000/-3.034 | -5.835/-4.191 | +0.000/-2.353 | 19 |
| H HY 720p | -4.423/-1.542 | — | -3.492/-0.833 | +0.000/-3.193 | -3.492/-3.487 | +0.000/-2.676 | 25 |
| H HY 1080p | -5.980/-2.432 | — | -4.601/-1.149 | +0.000/-2.733 | -4.601/-2.666 | +0.000/-1.535 | 30 |
| R Wan 360p | -2.955/-3.635 | — | -13.189/-4.041 | +0.000/-1.224 | -13.189/-5.450 | +0.000/-1.469 | 25 |
| R Wan 720p | -8.443/-10.967 | — | -20.105/-6.790 | +0.000/-6.784 | -20.105/-12.121 | +0.000/-5.719 | 32 |
| R Wan 1080p | -1.608/-3.674 | — | -5.033/-0.766 | +0.000/-2.079 | -5.033/-2.945 | +0.000/-2.196 | 27 |
| R Cog 360p | -2.873/-3.813 | — | -6.105/-1.674 | +0.000/-1.185 | -6.105/-2.961 | +0.000/-1.309 | 8 |
| R Cog 720p | -1.835/-7.852 | — | -24.485/-8.463 | +0.000/-5.277 | -24.485/-12.528 | +0.000/-4.440 | 25 |
| R Cog 1080p | -2.163/-8.186 | — | -4.614/-1.445 | +0.000/-7.078 | -4.614/-8.120 | +0.000/-6.773 | 16 |
| R HY 360p | -11.379/-9.208 | — | -20.845/-6.570 | +0.000/-1.959 | -20.845/-8.106 | +0.000/-1.645 | 31 |
| R HY 720p | -15.926/-6.312 | — | -12.805/-2.473 | +0.000/-9.381 | -12.805/-5.896 | +0.000/-3.510 | 30 |
| R HY 1080p | -12.950/-7.016 | — | -6.794/-1.971 | +0.000/-6.551 | -6.794/-7.403 | +0.000/-5.541 | 20 |

### Incremental guard cost

Triples = no switch or uncertainty in selection / switch only / both. All three retain the same warmup, duration and placement gates. All are **rescored with switch charges**. Slower counts iterations above L1; reserve misses count iterations failing the inflated-DAG deadline. Locks are task counts, not rank counts.

| Cell | L2 locks | Joint locks | Slower | Reserve misses | Naive vs L1 | Switch vs L1 | Both vs L1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H Wan 360p | 26/14/7 | 43/20/9 | 11/0/0 | 17/9/0 | +0.920/-1.872 | +0.000/-1.398 | +0.000/-0.453 |
| H Wan 720p | 43/42/24 | 36/33/17 | 7/0/0 | 23/21/0 | +0.059/-2.423 | +0.000/-2.243 | +0.000/-1.132 |
| H Wan 1080p | 45/42/21 | 48/44/30 | 9/0/0 | 23/23/0 | +0.085/-2.025 | +0.000/-1.919 | +0.000/-0.606 |
| H Cog 360p | 46/42/35 | 57/50/40 | 6/0/0 | 22/18/0 | +0.115/-3.690 | +0.000/-3.586 | +0.000/-2.654 |
| H Cog 720p | 43/42/36 | 45/43/37 | 2/0/0 | 12/11/0 | +0.003/-4.363 | +0.000/-4.352 | +0.000/-3.762 |
| H Cog 1080p | 43/41/41 | 46/44/44 | 3/0/0 | 4/1/0 | +0.004/-3.753 | +0.000/-3.645 | +0.000/-3.604 |
| H HY 360p | 45/45/28 | 43/42/22 | 1/0/0 | 22/22/0 | +0.003/-4.049 | +0.000/-3.965 | +0.000/-2.353 |
| H HY 720p | 50/50/39 | 54/54/36 | 1/0/0 | 24/24/0 | +0.002/-4.091 | +0.000/-4.081 | +0.000/-2.676 |
| H HY 1080p | 61/61/45 | 56/56/38 | 2/0/0 | 26/26/0 | +0.002/-3.343 | +0.000/-3.333 | +0.000/-1.535 |
| R Wan 360p | 49/35/31 | 60/58/52 | 2/0/0 | 9/8/0 | +0.033/-2.218 | +0.000/-2.106 | +0.000/-1.469 |
| R Wan 720p | 66/66/64 | 57/57/54 | 0/0/0 | 12/12/0 | +0.000/-6.103 | +0.000/-6.103 | +0.000/-5.719 |
| R Wan 1080p | 39/37/35 | 50/49/46 | 2/0/0 | 6/4/0 | +0.006/-2.555 | +0.000/-2.376 | +0.000/-2.196 |
| R Cog 360p | 42/42/38 | 45/45/42 | 0/0/0 | 7/7/0 | +0.000/-1.601 | +0.000/-1.601 | +0.000/-1.309 |
| R Cog 720p | 67/67/64 | 64/64/58 | 0/0/0 | 17/17/0 | +0.000/-5.348 | +0.000/-5.348 | +0.000/-4.440 |
| R Cog 1080p | 60/60/49 | 64/63/50 | 1/0/0 | 19/19/0 | +0.001/-9.152 | +0.000/-9.134 | +0.000/-6.773 |
| R HY 360p | 36/36/32 | 40/40/30 | 0/0/0 | 19/19/0 | +0.000/-2.908 | +0.000/-2.908 | +0.000/-1.645 |
| R HY 720p | 43/43/41 | 29/29/23 | 1/0/0 | 19/19/0 | +0.001/-5.028 | +0.000/-5.004 | +0.000/-3.510 |
| R HY 1080p | 36/36/34 | 33/33/31 | 1/0/0 | 10/10/0 | +0.002/-6.242 | +0.000/-6.237 | +0.000/-5.541 |

Across 900 source iterations the joint selector requests **870 → 824 → 659** locks. Charging switches removes all **49** modeled wall regressions vs L1; adding the residual reserve removes the **270** remaining deadline misses under the inflated model. This trades forecast savings for headroom: e.g. H Cog 360p vs L1 goes from +0.115/−3.690% to 0/−3.586% to 0/−2.654%. Its final 40 locks still include **31 at 1350 MHz**. There is no ban on low clocks or proof that all 31 are safe. L2 alone is an energy-only forecast, not a time win.

R103 does not dominate the older, less constrained CPU plans. The joint time delta is less favorable than R72 in every H cell except Cog 360p, and less favorable than R93 on R HY 720p and 1080p. The energy delta is less favorable on H Wan 360p/720p, H HY 360p, R Cog 360p/1080p, R HY 360p/720p and R Wan 1080p. Relative to R100's three H Cog plans, the estimated time benefit shrinks at all resolutions and the energy benefit shrinks at 360p and 720p. Comparisons with a changed Cog denominator are descriptive, not isolated treatment effects.

## What existing hardware receipts actually show [M]

R76 H100 v5 and R99 5090 complete `result_r75.json` only, not older smoke launches or partial logs. Four arms share IDs, work and replay receipts. Closed is a separate R68 launch, not an interleaved estimate of feedback's effect. All rows are the historical R72/R93 schedules. No R100 or R103 end-to-end measurement is inferred.

| Cell | L1 | L2 only | Joint open | Open vs L1 | Joint closed | Closed vs L1 |
| --- | --- | --- | --- | --- | --- | --- |
| H Wan 360p | -15.793/-6.123 | -1.582/-0.942 | -11.806/-7.110 | +4.735/-1.051 | -0.867/-4.171 | +17.725/+2.079 |
| H Wan 720p | -3.452/-0.706 | -0.357/-0.185 | -3.157/-0.697 | +0.305/+0.009 | -1.041/+0.278 | +2.497/+0.992 |
| H Wan 1080p | -2.245/-0.361 | -0.264/-0.071 | -2.033/-0.568 | +0.216/-0.208 | -0.536/+0.104 | +1.748/+0.466 |
| H Cog 360p | -6.014/+2.274 | -0.437/-0.076 | -2.780/+0.648 | +3.441/-1.590 | -0.552/+1.430 | +5.812/-0.825 |
| H Cog 720p | -5.861/-0.634 | -0.063/-0.044 | -5.833/-0.787 | +0.029/-0.154 | -5.456/-0.511 | +0.430/+0.124 |
| H Cog 1080p | -1.181/+0.137 | -0.011/+0.019 | -0.998/-0.092 | +0.185/-0.229 | -0.810/+0.000 | +0.376/-0.137 |
| H HY 360p | -7.720/-2.277 | +0.008/+0.033 | -7.659/-3.634 | +0.066/-1.389 | -7.355/-3.401 | +0.395/-1.150 |
| H HY 720p | — | — | — | — | — | — |
| H HY 1080p | — | — | — | — | — | — |
| R Wan 360p | -2.059/-1.326 | +1.033/+0.252 | -1.603/-3.032 | +0.465/-1.729 | -2.036/-4.401 | +0.023/-3.116 |
| R Wan 720p | -8.729/-2.361 | -0.043/-0.208 | -8.601/-8.900 | +0.140/-6.697 | — | — |
| R Wan 1080p | — | — | — | — | — | — |
| R Cog 360p | — | — | — | — | — | — |
| R Cog 720p | — | — | — | — | — | — |
| R Cog 1080p | — | — | — | — | — | — |
| R HY 360p | — | — | — | — | — | — |
| R HY 720p | — | — | — | — | — | — |
| R HY 1080p | — | — | — | — | — | — |

### Slowdown at acknowledged locks

Pair the same source iteration, task name and rank gang, L1→open Joint or Native→L2 only. Use max participant `active_ms` per task, not the iteration wall clock or per-rank duplicates. Actual = mean of `100 × (locked / Boost − 1)` over those tasks [M]. Each prediction column [C] is **mean predicted slowdown / mean absolute error in percentage points**. Last column is R103 mean absolute error of the incremental ms. The requested and acknowledged rung is not necessarily sustained SM frequency. Absent rungs or cells have no suitable pairs. No hidden interpolation. R100 and R103 share DiT elasticity, so the guard changes admission, not the curve's accuracy.

| Cell | Arm | Op/MHz | n | Actual | R72 | R93 | R100 | R103 | MAE ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H Wan 360p | joint | DIT/1350 | 12 | 19.59 | 19.78/24.18 | — | 10.99/27.71 | 10.99/27.71 | 66.45 |
| H Wan 360p | joint | DIT/1500 | 8 | 25.22 | 20.59/11.91 | — | 7.54/17.68 | 7.54/17.68 | 93.99 |
| H Wan 360p | joint | DIT/1650 | 6 | 11.90 | 9.47/15.26 | — | 4.71/17.91 | 4.71/17.91 | 72.80 |
| H Wan 720p | joint | DIT/1350 | 5 | 36.56 | 25.05/13.27 | — | 19.87/16.69 | 19.87/16.69 | 78.73 |
| H Wan 720p | joint | DIT/1500 | 3 | 6.65 | 22.04/15.39 | — | 13.62/6.97 | 13.62/6.97 | 119.40 |
| H Wan 720p | joint | DIT/1650 | 7 | 23.22 | 13.00/29.28 | — | 8.51/24.31 | 8.51/24.31 | 154.26 |
| H Wan 1080p | joint | DIT/1350 | 6 | 15.54 | 32.10/16.55 | — | 14.54/4.46 | 14.54/4.46 | 33.76 |
| H Wan 1080p | joint | DIT/1500 | 8 | 14.10 | 22.86/17.29 | — | 9.97/8.33 | 9.97/8.33 | 64.02 |
| H Wan 1080p | joint | DIT/1650 | 2 | -15.66 | 13.28/28.93 | — | 6.23/21.89 | 6.23/21.89 | 139.73 |
| H Cog 360p | joint | DIT/1350 | 16 | 27.50 | 29.41/18.33 | — | 25.48/15.49 | 25.48/15.49 | 55.66 |
| H Cog 360p | joint | DIT/1500 | 9 | 23.59 | 21.07/9.21 | — | 17.47/7.94 | 17.47/7.94 | 53.14 |
| H Cog 360p | joint | DIT/1650 | 3 | 9.54 | 11.78/2.40 | — | 10.92/1.38 | 10.92/1.38 | 18.35 |
| H Cog 720p | joint | DIT/1350 | 7 | 21.73 | 45.24/23.50 | — | 21.91/6.83 | 21.91/6.83 | 57.11 |
| H Cog 720p | joint | DIT/1500 | 2 | 4.73 | 30.88/26.14 | — | 15.03/10.29 | 15.03/10.29 | 588.19 |
| H Cog 720p | joint | DIT/1650 | 5 | 4.84 | 19.20/14.36 | — | 9.39/4.93 | 9.39/4.93 | 94.47 |
| H Cog 1080p | joint | DIT/1350 | 6 | 21.80 | 46.08/24.27 | — | 21.89/2.04 | 21.89/2.04 | 43.64 |
| H Cog 1080p | joint | DIT/1500 | 1 | 13.42 | 31.58/18.16 | — | 15.01/1.59 | 15.01/1.59 | 32.51 |
| H Cog 1080p | joint | DIT/1650 | 6 | 9.77 | 19.68/10.96 | — | 9.38/5.09 | 9.38/5.09 | 292.29 |
| H HY 360p | joint | DIT/1350 | 19 | 9.14 | 18.00/9.66 | — | 10.62/1.82 | 10.62/1.82 | 79.92 |
| H HY 360p | joint | DIT/1500 | 6 | 2.74 | 18.74/16.00 | — | 8.10/5.36 | 8.10/5.36 | 446.72 |
| H HY 360p | joint | DIT/1650 | 5 | 0.17 | 12.38/12.21 | — | 5.42/5.25 | 5.42/5.25 | 409.67 |
| R Wan 360p | joint | DIT/1650 | 16 | 46.32 | 0.80/45.52 | 27.39/21.75 | 37.40/13.91 | 37.40/13.91 | 74.84 |
| R Wan 360p | joint | DIT/1800 | 3 | 48.15 | 2.30/45.84 | 39.60/8.54 | 30.00/18.15 | 30.00/18.15 | 244.72 |
| R Wan 360p | joint | DIT/2100 | 1 | 29.38 | 0.71/28.66 | 22.56/6.81 | 18.37/11.01 | 18.37/11.01 | 139.16 |
| R Wan 720p | joint | DIT/1650 | 23 | 63.25 | 0.91/62.34 | 58.25/5.00 | 64.61/3.99 | 64.61/3.99 | 144.71 |
| R Wan 720p | joint | DIT/1800 | 2 | 52.71 | 0.74/51.97 | 48.66/4.05 | 52.17/1.53 | 52.17/1.53 | 92.90 |
| R Wan 720p | joint | DIT/2100 | 8 | 32.38 | 0.56/31.82 | 30.98/1.41 | 31.94/1.28 | 31.94/1.28 | 80.67 |

**The quoted 92% attribution did not reproduce.** For H Cog 360p open vs L1, the 11 iterations actually using 1350 (including mixed rungs) account for +1,700.93 ms of +3,884.08 ms, **43.79%**. Grouping by *planned* 1350 instead gives 23 iterations and **38.05%**. The 31 iterations with no lock at all still add 905.56 ms. These are exposure splits, not causal fractions. Among 16 actual 1350 gangs, R72 predicts +29.41% vs +27.50% observed (+20.74% median), not +46.3% vs +21.9%. A similar pair occurs at **1080p**, +46.08% vs +21.80%. Mean delivered readings at the 360p 1350 target were 1411.91 MHz. Even at that fixed target, measured mean stretch ranges from −2.11% at SP3 (n=2) to +41.42% at SP2 (n=7). The single-pair elasticity cannot resolve this spread.

The proxy does flag unsafe slack: on H Cog 360p, observed active-time stretch exceeded reconstructed Boost slack in 3/16, 7/9 and 2/3 gangs at 1350, 1500 and 1650. The guard on those old placements would still request some lock on 10, 2 and 1 respectively, none of the flagged gangs. A changed target or placement has no measured counterfactual. The open records lack cross-rank phase offsets; these reconstructions are not actual deadlines. See [attribution](attribution.txt) and the unlocked control in [diagnostics](diagnostics.txt).

Across observed joint DiT pairs on H, R72 → R103 mean absolute error (pp) is 17.505 → 11.062 at 1350, 14.299 → 9.591 at 1500 and 16.477 → 11.970 at 1650. H Wan 360p gets worse at all three. R has **Wan only**: 55.440 → 8.059, 48.295 → 11.501 and 31.467 → 2.361 at 1650/1800/2100. The corrected R93 is the more relevant RTX comparator: it beats R103 at Wan 360p 1800 and 2100. No matched RTX Cog/HY or locked VAE pairs. The [inventory](inventory.txt) separates the superseded H Wan v3 four-arm check and two all-Boost v2 closed launches instead of pooling repeats.

### Is L2 alone slack-free?

First five numbers are historical DiT gang counts [M]. Requested means a nonzero L2 lookup, admitted means the independent duration gate passed even if the request was zero, unseen means no exact warmup key. Remaining columns [C] use a latest-finish reconstruction on Native max-rank active times and edges, **not observed offsets**. Slack >30 and its overlap with admission are counts. Guard is the number the R103 selector would lock on that historical placement using actual admission. Short counts those with insufficient reconstructed slack for the forecast stretch and reserve. No warm gate removes just the exact-warmup match, not the 150 ms threshold. ΔE is the guarded selector's forecast on this one placement family vs its modeled Boost cost. This diagnostic never feeds planning.

| Cell | DiT | Requested | Admitted | Unseen | Locked | Slack >30 | Admitted + slack | Guard | Short | No warm gate | Guard ΔE % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H Wan 360p | 200 | 0 | 100 | 81 | 0 | 74 | 39 | 8 | 1 | 14 | -0.799 |
| H Wan 720p | 200 | 0 | 124 | 76 | 0 | 118 | 77 | 26 | 4 | 42 | -1.573 |
| H Wan 1080p | 200 | 0 | 150 | 50 | 0 | 81 | 61 | 17 | 6 | 25 | -0.731 |
| H Cog 360p | 200 | 0 | 122 | 78 | 0 | 100 | 56 | 33 | 3 | 63 | -1.722 |
| H Cog 720p | 200 | 0 | 101 | 99 | 0 | 100 | 47 | 34 | 2 | 71 | -2.435 |
| H Cog 1080p | 200 | 0 | 116 | 84 | 0 | 93 | 52 | 26 | 6 | 44 | -2.546 |
| H HY 360p | 200 | 0 | 134 | 66 | 0 | 94 | 60 | 29 | 4 | 47 | -3.048 |
| R Wan 360p | 200 | 0 | 112 | 88 | 0 | 136 | 57 | 25 | 0 | 85 | -1.076 |
| R Wan 720p | 200 | 0 | 108 | 92 | 0 | 150 | 70 | 61 | 1 | 140 | -6.704 |

**The historical arm was a no-op, not evidence that slack was absent.** The price function initializes every lookup to zero (`build_arachne_3model_monotonic_r72.py:174`); `plan_arachne_d46.py:39` copies that lookup to Native's separate `l2_sm_mhz`. `arachne_d46.py:135` reads precisely this field for L2 only. Every checked historical four-arm file had 400/400 zeros in this field over its measured plans. The joint overlay did not populate it. R103 selects L2 separately on Native's unchanged placement. A warmup gate cannot admit a lock that was never requested.

H HY 360p measured +58.22 ms / +1,007.27 J, R Wan 720p −282.66 ms / −6,442.17 J over 50 iterations. Neither difference can be credited to throttling. There were 60 and 70 admitted DiT tasks with more than 30 ms reconstructed slack. The historical-placement guard forecasts **29 / 61 locks**, unchanged time and **−3.048% / −6.704% energy** respectively. But **4 / 1** of those choices fall short under the measured-duration reconstruction. Relaxing the exact warmup requirement would expose 47 / 140 candidates, not proven safe opportunities. Keep the warmup gate and validate first. The separate R103 action table uses new warmups, so counts can differ.

### Online feedback, still part of L2

`SlackGuard` consumes the existing post-barrier gathered phase rows. A low-handoff peer, excessive clock wait, incomplete gang or failed admission vetoes the next matching shape/gang for the remainder of the cell. It cannot mint a new lock. It adds no synchronization and cannot undo a first occurrence. `guarded_replay` exposes the adapter in the new module; **stock R75 does not install it**. Its `--closed-loop-l2` still selects R68. The plan files encode the guarded open-loop choices, not executable policy code.

A chronological shadow pass on the eight historical closed receipts flags 65/137 locked gangs with at least one low-handoff peer; 42/137 match a veto from an earlier observation. This is exposure, not measured savings. Running with vetoes would change the next observations. The offline adapter tests do not verify daemon integration, zero overhead, timing or energy on hardware.

## Release boundary and next run

Unscaled R37 video traces, full BF16 per-block non-reentrant recompute DiT (Wan 30×12×128, Cog 42×48×64, HY 60×24×128), local no-grad VAE, upstream GA DAG replay with SDPA and no optimizer update. The RTX policy preserves activation offload for HY and Cog 1080p. See `[C].actions.<cell>.R103.workload` for actual H/W, B×F counts, layers/heads/dimension, tokens per clip (min, median, mean, nearest-rank p90, max, skew and population CV). No resizing, SP cropping or altered clip multisets. Candidate SP menus are the intersection of profiled widths, world, memory policy and head divisors: Cog 1/2/3/6; Wan 1/2/3/4/6; HY 2/4/6/8 (H), 4/6/8 (R). Divisibility alone does not authorize unprofiled SP12.

**Export:** [15 stock-R75 plans](per_cell_s2/SHA256SUMS), 900 paired iterations and 14,400 tasks across Native and CS, all checked with `load_plans`, CPU dry replay, SHA-256, `FLOP_r=1.0000`, `nat_nz=0` and `r=1`. The three R Wan cells pass the private R76 CPU adapter but stock preflight rejects `missing ATC46b executor builder` ([log](wan_preflight.log)); those forecasts are **not exported**. The 15 R101 reference cells available at sealing matched 900/900 Native prices, trials, selected seeds and placement hashes. They are not the same 15 as the export set: R Cog had no independent R101 receipt at sealing. It passed fresh paired-search audits and stock R75 preflight. R101/R102 and pinned sources were not modified.

**Brief FlexSP check [M].** R94's complete 16×5090 merge has a real regression: Llama3-8B balanced full vs Base **+0.609% T / +0.194% E**. Qwen2.5-7B Wikipedia full vs L1 trades **+2.450% T for −6.605% E** despite winning against Base. Check the incremental time gate, not the baseline. No FlexSP changes.

**Next run recommendation (not launched).** Start with H Cog 360p as the regression sentinel, then H HY 360p for the repaired L2-only arm. Use the sealed four-arm actions, matched source IDs, 10 warmups and 50 measured iterations; counterbalance order across repeat blocks. Record delivered clocks, admission and minimum peer handoff, transition waits, per-task offsets and NVML energy. Run the veto path in a separate matched block only after staging and verifying the private adapter; do not mislabel stock R68 as R103. Require lower paired wall and energy vs Native and non-increasing wall with lower energy vs L1 in **each** cell, with repeated-block uncertainty. Fall back to L1 if incremental timing fails; reject a cell if L1 itself regresses. Do not promote HY 720p on the strength of this VAE fit. Obtain a new independent batch-stratified validation set and the missing matched RTX Cog F45 DiT receipt before broad claims.

[Reproduction and problems](RECORD.md) · [arithmetic check](verification.log) · [diagnostics](diagnostics.txt) · [contrasts](contrasts.txt) · [bundle manifest](per_cell_s2/SHA256SUMS)
