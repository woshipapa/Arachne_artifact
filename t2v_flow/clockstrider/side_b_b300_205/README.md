# ClockStrider on eight B300s

Source review branch for the Arachne implementation of the five-arm experiment. The upstream tree is unchanged. Source paths below this folder match the experiment checkout. Run `sha256sum -c SHA256SUMS` here to verify exact file contents.

The model runner, sparse calibration, planner and audit are under [the model package](experiments/b300-atc-26-video-varlen-dp4-all8gpu/b300v58/arachne/). Shared timing, reset readback, host clock client, sequencer and worker entry live [one level up](experiments/b300-atc-26-video-varlen-dp4-all8gpu/b300v58/). The separate switching probe uses the video communicator inventory. Offline receipt validation lives in [tools](tools/). The worker entry is `launch.main()` inside the signed lease.

This is a source snapshot. It does not publish the external supervisor, hardware identity, site configuration, input tapes, profile payloads, checkpoints or experimental receipts. The signed controller, matching ledger checkout, pinned references and local calibration are required for hardware execution. No embedded credentials or standalone clock grants are provided.

Base and L1 are Boost-only. The closed-loop feedback belongs to L2. The measured inputs are 10 through 59. Validation and controller probes are disjoint from the comparison. This branch makes no performance claim.
