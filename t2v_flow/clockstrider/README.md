# ClockStrider Extension for Arachne (`clockstrider-freq-codesign`)

All upstream Arachne planner and executor code (`t2v_flow/planner/`, `DitPredictor`, `VaeSystemPredictor`, `DynamicForwardStepHandler`) remains **untouched**.

## Fair-Baseline & Calibration Protocol
- **Frequency-blind sparse baseline**: Native Arachne fits its own parametric predictors strictly on the same typical sparse pilot anchors as ClockStrider (no full dense-grid lookup, no L2 DVFS gift). Dense measurements remain strictly out-of-sample ground truth for validation MAPE.
- **Symmetric offload accounting**: When memory limits require activation offload, identical offload settings and D2H/H2D transfer windows are timed symmetrically on every arm.
- **Zero-sync online closed-loop L2**: Reuses existing task handoff/barrier timestamps with zero extra CUDA synchronizations, 2-iteration EMA hysteresis (`>3%` slack steps down 1 rung), and immediate rollback on `>0.5%` iteration-time overshoot.

## Included Modules
- `../clockstrider_freq_adapter.py` — thin EDP cost adapter fed into unmodified Arachne GA scheduler.
- `closed_loop_l2.py` — shared 2-iter EMA hysteresis + overshoot rollback rung controller.
- `arachne_closed_loop_l2.py` — DAG handoff-slack estimator and per-phase feedback overlay.
- `test_clockstrider_arachne.py` — standalone CPU verification suite.

Run tests:
```bash
~/.venvs/svc/bin/python -IB t2v_flow/clockstrider/test_clockstrider_arachne.py -v
```
