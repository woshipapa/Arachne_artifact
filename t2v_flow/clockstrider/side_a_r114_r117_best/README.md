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

The pure-Python import closure is bundled, including
`prepare_arachne_d46_equal_seed.py`, `arachne_closed_loop_l2_r68.py`,
`closed_loop_l2_r68.py`, `arachne_closed_loop_v2_r108.py`, `profiles_r108.json`,
`h100_atc47_exec_ga_dags_v4.py`, `prepare_16h100_live_r117.py`, and the host-free
`launch_profiles_r53.py` stub. The r114 modules resolve the bundled helpers
automatically. The r117 menus and receipt reader import without the site runner;
site execution raises a clear error when that runner is absent.

Pure-code behavioral tests run on CPU. Tests requiring sealed local plan bundles,
live broker receipts, or the historical r115 notes tree skip when those inputs
are absent. No substitute evidence is supplied.

Run `~/.venvs/svc/bin/pytest -q t2v_flow/clockstrider/test_clockstrider_arachne.py t2v_flow/clockstrider/side_a_r114_r117_best` from the repository root.

`SHA256SUMS` covers every other file in this directory, using relative filenames;
the manifest itself is excluded to avoid a self-referential digest.
