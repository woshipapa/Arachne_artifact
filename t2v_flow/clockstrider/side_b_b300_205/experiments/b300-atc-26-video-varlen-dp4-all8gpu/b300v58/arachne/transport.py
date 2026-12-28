"""Single-host R102 adaptation. Real rank services share one physical host."""

from importlib.util import module_from_spec, spec_from_file_location
import sys
from protocol import PINS, digest, require


def broker_class(root):
    name = "_b300_pinned_broker"
    if name in sys.modules:
        return sys.modules[name].MultiBrokerRuntime
    rel = "common/arachne_runtime_broker_r102.py"
    path = root / rel
    require(digest(path) == PINS[rel], "broker changed")
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    # The pinned code bypasses singleton groups by default. Keep their
    # explicit group even in the cache fast path, never an implicit WORLD.
    source = path.read_text()
    old = "group = self.groups[ranks] if len(ranks) > 1 else None"
    require(source.count(old) == 1, "unexpected broker dispatch")
    exec(
        compile(source.replace(old, "group = self.groups[ranks]"), str(path), "exec"),
        mod.__dict__,
    )
    if sys.version_info < (3, 13):
        # Worker ranks have independent resource trackers. Only the allocator
        # owns unlink. Mirror Python 3.13's track=False on peer attachments.
        from multiprocessing import resource_tracker

        shared = mod.SharedMemory

        def attach(*args, **kwargs):
            shm = shared(*args, **kwargs)
            if not kwargs.get("create", False):
                resource_tracker.unregister(shm._name, "shared_memory")
            return shm

        mod.SharedMemory = attach
    route = mod._routing

    def balanced(tasks, hosts, multi):
        # R102 normally picks one eligible broker per physical host. B300 is
        # single-node. Keep the original GET/cache decisions and physical
        # hostname for IPC. Assign disjoint edges to distinct local services.
        require(multi and len(set(hosts)) == 1, "single-node multi-broker only")
        producers, brokers, edges, getters = route(tasks, hosts, multi)
        load = [0] * len(hosts)
        for source in sorted(getters):
            if getters[source]:
                publisher = producers[source]
                rank = min(
                    range(len(hosts)), key=lambda r: (load[r], r != publisher, r)
                )
                brokers[source] = rank
                load[rank] += 1
        return producers, brokers, edges, getters

    mod._routing = balanced
    return mod.MultiBrokerRuntime


class Fences:
    """The data edge is enforced by R102. For other ordering edges each
    destination waits for all nonlocal parent participants, including peers
    outside its new gang. Post receives before execution, then drain sends.
    """

    def __init__(self, tasks, torch, dist, rank):
        self.incoming = [[] for _ in tasks]
        self.outgoing = [[] for _ in tasks]
        self.pending = []
        self.torch, self.dist = torch, dist
        names = {t["name"]: i for i, t in enumerate(tasks)}
        for i, t in enumerate(tasks):
            for name in t["dependencies"]:
                if name == t["args"].get("data_source_task"):
                    continue
                j = names[name]
                require(j < i, "out of order")
                tag = 3000 + 8 * i + j
                for src in tasks[j]["gpus"]:
                    for dst in t["gpus"]:
                        if src == dst:
                            continue
                        if rank == dst:
                            x = torch.empty(1, dtype=torch.int32)
                            self.incoming[i].append(
                                (dist.irecv(x, src=src, tag=tag), x)
                            )
                        if rank == src:
                            self.outgoing[j].append((dst, tag))

    def before(self, i):
        for work, _ in self.incoming[i]:
            work.wait()

    def complete(self, i):
        for dst, tag in self.outgoing[i]:
            x = self.torch.ones(1, dtype=self.torch.int32)
            self.pending.append((self.dist.isend(x, dst=dst, tag=tag), x))

    def drain(self):
        for work, _ in self.pending:
            work.wait()


def join_shm_tracker():
    """Reap the dedicated rank's CPython helper after all broker users close.

    A rank that exits after unlinking its pool can still leave a zombie
    resource tracker for the guarded session's subreaper. Only wait for the
    child created by this process. Never signal or wait for arbitrary PIDs.
    """
    from multiprocessing import resource_tracker

    tracker = resource_tracker._resource_tracker
    if tracker._pid is None:
        return False
    tracker._stop()
    require(tracker._pid is None and tracker._fd is None, "tracker still active")
    return True
