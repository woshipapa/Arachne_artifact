# ClockStrider H200 execution review for Arachne_artifact

Pinned upstream base `187e85458b9758e0fefc1530821fc718b3227dff`. The branch adds this directory to the base. All other upstream files are unchanged.

## Execution and review

Start at `experiments/h200-clockstrider/d58/run.py`. It dispatches the underlying workloads, sparse measurement and the main replay. Scripts for both frameworks are present because the deployed worker uses a common dispatcher. The two systems have independent reference dependencies. The shared source directory one level up contains the accounting and collective helpers.

`video58.py` encodes and reassembles BF16 latents. `video_replay.py` uses the R102 transport implemented in the pinned upstream files with the same broker, prefetch and buffer behavior across arms. `price_video.py` and `plan_video.py` isolate the original cost and GA path from the sparse L1 and L2 path. The VAE timing branch depends on local shard frames. `controller108.py` checks and evaluates the R108 logic with H200 safety conditions. `video_init58.py` is enabled only for separately registered operator diagnostics. The canonical 8- and 16-device CogVideoX sets both use 1, 2, 3 and 6. Earlier extension sets remain identifiable through their own registrations. Matched controls are in `matched.py` and `global58.py`.

* `canonical58.py`, `order58.py`, `fair58.py` and the relevant planner define the sealed input and candidate checks. Use the order file tied to the receipt. The balanced protocol measures each input under each arm. Ten warmup inputs per arm precede fifty measured inputs per arm.
* `policy58.py` selects initial targets, including a distinct control at the original placement. Base and L1 stay at Boost. Both the open and feedback paths belong to L2.
* `replay58.py`, `io58.py`, `latest58.py` and `clock_segments.py` implement the actual five-arm application window and the asynchronous writer. On each card the readings are e0, t0, work and final barrier, t1, e1. Total time uses the longest local integer interval. Total energy includes every board's counter difference. The calibration recipe in `pilot.py` measures operator service separately, with clock selection outside its window.
* `d49.py`, `cuts58.py`, `boundary58.py` and `settle58.py` preserve rank-local integer accounting, readbacks and command boundaries. `report58.py` and `gate110.py` keep evidence and performance checks separate.

## Independent FlexSP feedback comparison

The optional `R72-feedback-v2` registration enables `causal58.py` in the shared runner. This affects only FlexSP L2-full. The controller derives a duration ratio from completed full-arm task windows and the realized target. It applies a span-2 exponential average to future timing predictions for the same decoder, parallel width, static target and device. Targets start at the original static solution. A one-step move must pass slack, critical path, switch, training residual and total board energy checks. A complete input under all five arms is required before updating history. Initialization and warmups never update this state. The original feedback path and the video controller remain independently selectable. Runtime write, readback and rollback evidence is required to interpret either path.

## Optional final DiT release

Only video plans explicitly bound to `dit-terminal-quarter-v1` use this diagnostic. Every arm observes the final local DiT through the same non-timing event at the start of the last quarter of checkpoint recomputation. A background observer queries completion. For a nonzero target it submits the release to the existing asynchronous writer. The original end-of-stream check is retained as fallback. The controller still sees the full measured work interval. A short lock is not counted as a full-phase lock. `terminal/evidence.py` limits sampled support to adjacent in-tolerance observations within the task after the set call and before the release request. The runner records fallback, missed deadline and insufficient coverage separately. The original release schedule remains available for all prior plans. This option has no effect on FlexSP.

The CPU cases in `terminal/test_dispatch.py` and `terminal/test_checkpoint.py` exercise races and check gradient preservation during checkpoint recomputation. They perform no hardware measurement.

## Code identity and scope

Current sources and prior deployed variants under `earlier/` are indexed by filename and full content SHA-256. The subdirectory under `earlier/` is a short digest prefix. Match the full digest in `SHA256SUMS` to the original per-file binding to select an older variant. This archive contains execution, planning and analysis code. Data, plans, model inputs, measurements, site identity, scheduler, deployment harness, launch instructions, credentials and machine paths stay outside the distribution. The path-only `package58.py` supplies the constant used by the analysis code. A real launch depends on separately provisioned identities, inputs, guarded infrastructure and original pinned sources.

`UPSTREAM.tsv` points to exact public files by repository, commit, path and SHA-256. `COMPONENTS.tsv` also lists the digest of a source whose selected functions appear under `loaded/`. These are source excerpts selected by the same AST predicates as the H200 adapter. The full-file digest applies to the original file. The excerpt has a distinct SHA-256 in this directory. Keep the full-file checks enabled in the actual runner.

## Local source check

Run `python3 -B check_release.py` in this directory with Python 3.11 or later. It validates the manifest and compiles the Python sources in memory. To check the upstream entries, pass one `--upstream NAME=PATH` argument per repository in `UPSTREAM.tsv`, using local clones containing the pinned objects. These checks require no accelerator and do not run an experiment.
