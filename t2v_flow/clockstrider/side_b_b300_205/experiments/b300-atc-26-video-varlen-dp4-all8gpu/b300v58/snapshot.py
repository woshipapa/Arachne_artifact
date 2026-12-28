"""On-host passive checks between, never during, clock-scope operations."""

from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, csv

root = Path.cwd()
sys.path.insert(0, str(root / "harness"))
import clock_lease as c
import clock_supervisor as s

phase = sys.argv[1]
assert phase in ("before", "after")
locks = []
for path in [s.NODE_LOCK, Path("/tmp/exp-exchange-gpu.lock")]:
    locks.append(s.acquire(path))
assert not any(os.path.lexists(f) for f in (s.SINGLE, c.LEASE_DIR))
readback={}
try:
    ids, rows = c.idle(evidence=readback)
except c.Unsafe as exc:
    if phase == "before":
        # Preserve the failed rows without device IDs. Never wait, set or retry here.
        print("ADMISSION_REFUSAL", str(exc), json.dumps(readback.get("readback"), separators=(",",":")), file=sys.stderr, flush=True)
        raise SystemExit(1)
    raise
q = "index,name,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.active,utilization.gpu,memory.used,power.limit"
data = list(
    csv.DictReader(c.run_smi("--query-gpu=" + q, "--format=csv").splitlines(), skipinitialspace=True)
)
assert sorted(int(r["index"]) for r in data) == list(range(8))
assert not c.holders()
for p in Path("/proc").glob("[0-9]*/cwd"):
    try:
        where = Path(os.readlink(p))
        assert not where.is_relative_to(root / "experiments")
    except (FileNotFoundError, ProcessLookupError):
        pass
print(
    json.dumps(
        dict(
            host_monotonic_ns=__import__('time').monotonic_ns(),
            at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            devices=data,
            count=len(ids),
            verified_idle=rows,
            holders=0,
            remaining_workers=0,
        )
    )
)
