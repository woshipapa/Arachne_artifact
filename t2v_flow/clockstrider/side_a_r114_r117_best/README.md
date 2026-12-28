# ClockStrider r114–r117 optimization snapshot

Portable source snapshot; CPU checks are regression evidence, not measured GPU
savings. No device operations are needed for the standalone tests.

- **`inherited_hold`** bridges a short VAE between eligible locked DIT phases
  only when the entire gang inherits the same rung and handoff slack covers
  its predicted slowdown. It does not count as a fresh lock.
- **`tail_park`** parks deterministic tail idle only after compute, publication,
  and fence obligations complete, with positive predicted net savings and an
  independent early Boost restore.
- **`f_delivered` / `dE_switch`**: admission models delivered Boost rather than
  nominal clock; switch energy uses the exact closed-form linear-ramp power
  integral, including signed deltas against the starting-clock baseline.
- Elasticity depends on SP compute share and fabric. Leave-one-SP-out validation
  gates the fit; missing anchors or insufficient accuracy retain the constant
  fallback. Simulation projections remain distinct from measurements.

## B300 hardware audit requirements

The audited B300 power cap is **P_cap = 1100 W**. Post-ACK dual-probe scheduling
must enforce a hard deadline; reset has a separate tail budget. Split safety-check
timing from the measured work interval. Closed-loop state uses bucketed keys and
an explicit un-veto rule for safe re-admission. These are integration requirements;
this source snapshot does not claim to implement or hardware-verify every audit
update. The unchanged 1400 W value in the r115 clock-band regression is a synthetic
mathematical fixture, not a B300 hardware configuration.

Pure-Ulysses conservation requires `(Ulysses, Ring) = (SP, 1)`. Baseline purity
requires **0 low-clock fit rows, 0 locks, and 0 writes on Base**, and **0 writes
on L1**. Do not use projected results as evidence of those hardware invariants.

## Dependencies and adaptations

All nine requested Python files are included. Production computations are unchanged.
The r114 worker requires `arachne_closed_loop_v2_r108`,
`exec_arachne_upstream_flow_r102`, and their transitive runtime helpers; its campaign
also requires `broker_campaign_r105`. Some older helpers exist elsewhere in this
repository, but the complete r108 stack is absent and is not fabricated here.
The r114 test module explicitly skips at collection when r108 is unavailable.

Two r117 campaign tests require `prepare_16h100_live_r117` and historical evidence;
a fixture explicitly skips only those tests when the helper is unavailable. The
four standalone simulator tests still execute. The r115 offline smoke test requires
the external historical notes tree (reports, profiles, and specification); it skips
when that specification is absent. All original assertions remain intact. Offline
evaluation retains its relative notes-tree lookup and needs the actual evidence
supplied in that layout. No private absolute paths or substitute evidence are used.

Run `~/.venvs/svc/bin/pytest -q` against the three `test_*.py` files in this directory.
The r115 benchmark defaults to simulation; live mode is outside this validation.

`SHA256SUMS` covers every other file in this directory, using relative filenames;
the manifest itself is excluded to avoid a self-referential digest.
