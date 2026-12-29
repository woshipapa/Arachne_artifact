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

## H200 R122 and R123 review

The opt-in path in `run.py` dispatches a version-bound plan to `unified221/replay.py`. The integration uses the portable sources from `7aaf58753167d33da3260743e03b78876ccbf9d4`. The original default dispatch remains available for historical replays. The current policy follows two levels. L1 plans placements. L2 executes static clocks and its full variant also uses feedback from earlier measured windows of the same arm. Input order follows a rotating forward/reverse square for five arms and ABBA/BAAB pairs for the uniform two-arm comparison.

* `unified221/steps.py` is the shared execution path. Video measurements count attention collectives and the full blocking BF16 gradient transfer to the CPU. All arms share the broker, latent handoff, admission and gradient paths. `unified221/topology.py` expands two-host splits only in the optimized search and preserves the original baseline scheduler. The measured physical rank assignment is a bijection.
* `unified221/physics.py`, `decision.py` and `feedback.py` separate SM compute and communication and charge the switching energy and both switching intervals. The controller distinguishes a physical phase from a placement. `program.py` checks local remaining dependencies before considering a park. A phase without known support contributes zero to the lower bound. `clock.py` uses one writer and a persistent timer per device. `receipt.py` retains the original integer endpoints and separates planned targets, hardware operations, inherited holds, queue delays and observations.
* Run the included synthetic CPU tests with Python 3.11, PyTorch, NumPy and pytest. Change directory to `experiments/h200-clockstrider/d58`, set `PYTHONPATH=.:..` and run `python -B -m pytest -p no:cacheprovider -q unified221/tests test_primes58.py`. DiT fitting requires the exact upstream numerical solver identified in `UPSTREAM.tsv`. Tests that require site receipts or registered inputs are evaluated in the experiment repository. They are excluded from this distribution.
* The operator supplies the complete sealed plan, preflight records and runtime dependencies. This distribution excludes private workload inputs, raw measurements, machine identity and launch infrastructure.

This directory includes only the video controller dependencies. The optional language controller is loaded solely by the language path in its own repository.

## R123 optional release timing and transport verification

The default release point is unchanged. Independent trials use the final
local DiT only. Record completion on the existing stream, query once after
the first blocking BF16 gradient copy and submit the return to Boost only
if the following clock is zero. The endpoint and all CPU accumulation
remain inside each measurement. Check every interval including the host
transfer. Missing event completion or sampled coverage below half of a
locked terminal task disqualifies the trial. The input, phase assignments
and full forecast remain tied to the sealed parent. No field enables a
new main experiment without separate registration.

The two-node path checks enrollment against the individual run's code
and verifies link measurements independently for attention and full
gradient traffic. Only the enrollment selector and offline auditor are
provided. Deployment, device lists, real measurements and inputs remain
outside this distribution. Unit tests use generated data.

## R120 VAE and deep-clock revision

The two R123 clock and uniform modules now use the revised physics
selector with a 1.12 safety factor and a compute fraction of 0.80.
The H200 menu extends to 1050 and 900 MHz. A clock is admissible only
below delivered Boost. Uniform placement is identical on both arms and
the slowest group stays unlocked. The runtime checks the per-group floor
independently. Unmeasured language compute frequencies stay disabled.

The video VAE response compares batched and pooled relative-error fits
on training-only folds independently for time and per-rank energy. A
second leave-one-out layer estimates uncertainty. The 700 W model ceiling
never clips board samples. The historical schedule and the new plan are
bound to different prediction records. Synthetic tests include droop,
critical groups, short phases, measurement support and unknown batches.
Fitting uses SciPy NNLS and NumPy.

The video-only package binds the unused language field by digest and rejects language execution.

## Direct clock and two-host calibration

The optional supplement measures 1050 and 900 MHz against their own
training-only Boost pairs. Droop can disable an individual rung.
Unmodified native planning is isolated from these data. The original
grids and the first-copy experiment have distinct bindings and verdicts.

The paired control uses the independently measured transport route.
For local and mixed Ulysses operators it audits each forward, recompute,
backward, blocking BF16 gradient copy and actual peer bytes. It also tests
latent identity, pinned-memory reuse, 64 and 1024 MiB gradient reduction
and balanced 900 MHz barrier power. Single-node widths use the measured
increment over the two local nodes, while widths larger than one node use
their own training residual. All three checks on clock timing, gradient
participation and actual frequency samples are independent of predictions.

The standalone recovery trial requires an immutable parent and checks
terminal clock coverage. It separately records the 120 ms deadline and a
500 ms effective parking minimum. Existing application packages retain
their own original settings. For an optional 16-process CPU check, set
GLOO_SOCKET_IFNAME to the loopback interface and run unified221/tests/probe_ops.py
from the same directory and environment as the synthetic test suite.
Site-specific tests, machine enrollment and measurements stay outside this package.

## Per-device recovery audit

A separate optional video qualification binds the unchanged parent plan,
16 distinct ranks, both nodes and the selected link. Its evidence requires
300 ordered windows per device including 50 warmup windows. Every nonzero
terminal phase needs observed clock coverage of at least half its duration.
An incomplete trace on either node disqualifies the trial. Replay uses the
registered controller timing. No normal arm opts into the trial by default.
Only synthetic tests accompany the offline verifier.

## Uniform control link contract

The fixed 16-device video control uses four local groups of four devices.
Each DiT task now carries its explicit directional byte count, including
zero bytes on local groups. Preflight checks group membership, accounting
and the independent Cog SP4 control. The five-arm Cog widths remain
1, 2, 3 and 6. The runtime still requires full agreement with measured
per-rank payloads.

## Shared memory observation in the two-node control

Once all transfer meters have stopped and all actors have read the final
pool snapshot, the control joins the CPU ranks before releasing storage.
This keeps an early owner from unlinking a segment while a peer counts
segments. No extra join runs inside a transfer or application interval.

## H200 grouped gradient measurement

The grouped control uses three windows of eight consecutive 64 MiB BF16
allreduces. Each operation uses distinct values and records device-local
timestamps. The elementwise check runs after the window. Energy comes
from the three original windows only. The average per operation is the
total over 24 calls divided by 24. The 1024 MiB control is unchanged.

The CPU Gloo probe uses 16 processes and 4096 bytes in each direction.
It exercises payload and sequence checks without reporting GPU energy.

## Opt-in dual-node TCP liveness and fault capture

Keep the previously sealed inputs, all five arms and release rules identical.
The retry protects only reciprocal TCP connections owned by two participating
workers on different sites. Validate the entire connection set and kernel
options outside the measurement windows. This is a diagnostic intervention
for a stalled preheat. The underlying fault has not been conclusively identified.
Worker exceptions are recorded before process-group teardown can block.

Run unified221/tests/probe_peers.py on CPU with CUDA visibility disabled.
The additional probe_peer_broker.py uses the original R102 implementation
provided by the operator. It covers two publishers, error propagation,
prefetch, shared host transfers and recovery with synthetic BF16 payloads.
Keep private launch configuration and all run outputs outside this tree.

## Matched SP2 communication control

The executor validates both registered method orders on the same shape and
the same two active ranks. The pure checks in diagnostics/r104_ledger.py
recompute per-direction bytes, call counts, path exclusivity, and the logical
attention work. Count power readings above 700 W and the NVML 0x4 bit
separately on the exact interval. Preserve the R104 shard-local SDPA mean
interpretation of Ring. This control does not establish equivalence to
global softmax. Only shape validation, measurement code and CPU tests are
included here. Infrastructure, machine identities, plans and runs are excluded.

## Independent two-node Cog 360p validation

The opt-in variant checks the existing backward event once after the first
blocking gradient copy and accumulation that reaches one third of the
participating bytes. The common SP1 admission and local BF16 tensor layout
must agree before warmup. For the pinned 42-block implementation the
boundary falls after copy 56 of 168. The trigger compares cumulative bytes.
The original measurement includes the rest of the gradient pass.

All five arms record the same marker. Base and L1 stay unlocked. The test
checks both fresh and accumulated gradients, asymmetric tensor sizes,
missing participants, marker tampering and the existing completion fallback.
This variant is confined to the registered 16-card video validation. The
shared runtime also runs language workloads, which never enable this path.

## Two host video topology and independent validation

For the R124 video protocol, both upstream GA searches enumerate single-host
and cross-host choices using the same scheduler session. The calibration
consumes sparse Boost measurements and a separate transport probe. It
preserves the upstream prediction code and the per-width scoring function.
When a group exceeds host capacity, both searches decompose an inclusive
price with a measured communication floor and apply the aligned network
factor once. The benchmark input and score files remain operator supplied.

The selected native seed stays unchanged. The optimized candidates keep
their physical GA ranks, with a placement change only for an eligible
single-host VAE and its single DiT consumer. The former fixed permutation
remains available for historical replay. The independent validation uses
the same BF16 copy boundary and qualification criteria across all arms.

The shared planner, replay checks and CPU tests are included in both
execution trees. The language planner does not use this topology change.
Earlier notes on asymmetric splits refer to the older video protocol.

## Control dependencies after video placement changes

An explicit control dependency can survive a placement change which
separates all predecessor and successor ranks. In that case each predecessor
sends a completion byte to each successor after its existing phase and
publication. Each receiver waits for all of its incoming completions. The
original shared-rank rule, R102 payload ownership, physical ranks, input
order, clock policy, timer and accounting stay unchanged.

The optional 16-process Gloo loopback check takes an operator-supplied
video plan. It delays the last source on every disjoint control edge and
checks readiness at every receiver. It contains no GPU measurements.

## Wide video pilot connectivity

The two-site video service grid with SP12 has four inactive participants.
Their default group can wait up to 30 minutes for an entire model pass.
Per-transfer, broker and local progress deadlines are unchanged. Before
and after acquisition the two endpoint sets and TCP keepalive options are
verified. Only existing connections between workers are eligible. The
optional CPU probe uses 16 loopback ranks and 16 channels. Its elapsed
time is a protocol check and contributes no calibration or GPU result.
Language service measurements use their existing group settings.

## Code identity and scope

Current sources and prior deployed variants under `earlier/` are indexed by filename and full content SHA-256. The subdirectory under `earlier/` is a short digest prefix. Match the full digest in `SHA256SUMS` to the original per-file binding to select an older variant. This archive contains execution, planning and analysis code. Data, plans, model inputs, measurements, site identity, scheduler, deployment harness, launch instructions, credentials and machine paths stay outside the distribution. The path-only `package58.py` supplies the constant used by the analysis code. A real launch depends on separately provisioned identities, inputs, guarded infrastructure and original pinned sources.

`UPSTREAM.tsv` points to exact public files by repository, commit, path and SHA-256. `COMPONENTS.tsv` also lists the digest of a source whose selected functions appear under `loaded/`. These are source excerpts selected by the same AST predicates as the H200 adapter. The full-file digest applies to the original file. The excerpt has a distinct SHA-256 in this directory. Keep the full-file checks enabled in the actual runner.

## Local source check

Run `python3 -B check_release.py` in this directory with Python 3.11 or later. It validates the manifest and compiles the Python sources in memory. To check the upstream entries, pass one `--upstream NAME=PATH` argument per repository in `UPSTREAM.tsv`, using local clones containing the pinned objects. These checks require no accelerator and do not run an experiment.
