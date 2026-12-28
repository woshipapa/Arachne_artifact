"""CPU teardown regression. Run in a dedicated child-reaper process on Linux."""

from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import subprocess
import sys

from transport import join_shm_tracker
from protocol import require


def rank(mode):
    block = SharedMemory(create=True, size=4096)
    block.close()
    block.unlink()
    if mode == "join":
        require(join_shm_tracker(), "missing owning tracker")
        require(not join_shm_tracker(), "already closed")


def compare():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "harness"))
    import clock_process

    clock_process.install()
    for mode in ("exit", "join"):
        children = [
            subprocess.Popen([sys.executable, "-B", __file__, mode]) for _ in range(8)
        ]
        require([p.wait(timeout=60) for p in children] == [0] * 8, "rank failed")
        left = clock_process.drain()
        print(mode, "adopted", left, flush=True)
        if mode == "join":
            require(left == 0, "unexpected reparented tracker")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        rank(sys.argv[1])
    else:
        compare()
