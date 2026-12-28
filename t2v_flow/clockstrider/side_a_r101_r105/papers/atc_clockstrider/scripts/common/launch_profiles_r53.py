"""Host-free public stub for standalone Arachne imports.

Site SSH launching is intentionally omitted from the public repository.
Use provisioned `torchrun ... --execute` directly.
"""
from pathlib import Path

TURNKEY = Path(__file__).resolve().parents[4] / "icml27_clockstrider/notes/r76_arachne_turnkey"
HOSTS = {"h100": (), "5090": ()}
ROOT = {"h100": "/tmp", "5090": "/tmp"}
SCP = ["scp"]
NODE = Path(__file__)
WORKER = b""


def launch(*args, **kwargs):
    raise RuntimeError(
        "site SSH launch is disabled in standalone public repository; "
        "use provisioned torchrun --execute"
    )
