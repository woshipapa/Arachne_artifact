"""Apply one independently certified Gloo path to every 16-card video arm."""

from collections import Counter
import torch
import torch.distributed as dist
from fabric import cross, staged, completed_transfer
from io58 import touch
from lanes58 import Lanes, signature
from link58 import bytes_per_direction
from register import write, VIDEO


class Direct:
    """Original host staging with payload counters."""

    def __init__(self, pg, rank, ranks):
        self.group = pg
        self.peer_count = sum(rank // 8 != r // 8 for r in ranks)
        self.calls = self.tx = self.rx = 0

    def exchange(self, out, x):
        assert x.dtype == out.dtype == torch.bfloat16
        src = x.contiguous().view(torch.uint8).cpu()
        dst = torch.empty_like(src)
        dist.all_to_all_single(dst, src, group=self.group)
        out.view(torch.uint8).copy_(dst)
        self.calls += 1
        self.tx += src[0].numel() * self.peer_count
        self.rx += dst[0].numel() * self.peer_count
        completed_transfer()


def mixed(plan):
    return sorted(
        {
            tuple(t["gpus"])
            for rec in plan["records"]
            for arm in ("base", "l1")
            for t in rec[arm]["tasks"]
            if t["args"]["task_type"] == "DIT" and cross(t["gpus"])
        }
    )


def install(plan, groups, rank, device, gather, group):
    from fabric import bind_gang

    cert = plan["chronology"]["video_link"]
    count = cert["channels"]
    assert count in (0, 4, 8, 16) and plan["world"] == 16 and plan["kind"] == "video"
    lanes = [group(tuple(range(16))) for _ in range(count)]
    rows = []
    for gang in mixed(plan):
        if rank in gang:
            pg = groups[gang]
            assert staged(pg) and dist.get_world_size(pg) == len(gang)
            pipe = Lanes(rank, gang, lanes) if lanes else Direct(pg, rank, gang)
            x, ref = signature(gang, rank, 131071, device)
            out = torch.empty_like(x)
            pipe.exchange(out, x)
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
            assert (
                pipe.tx
                == pipe.rx
                == 2 * 131071 * sum(r // 8 != rank // 8 for r in gang)
            )
            bind_gang(pg, pipe)
            rows.append(dict(ranks=gang, remote=pipe.tx))
        touch()
    allrows = gather(rows)
    for r, record in enumerate(allrows):
        assert [row["ranks"] for row in record] == [g for g in mixed(plan) if r in g]
    if rank == 0:
        write("mixed-admission.json", dict(choice=cert, ranks=allrows))


def check(plan, t, ranks):
    assert sorted(ranks) == t["gpus"]
    b, f, h, w = t["shape"]
    left = sum(r < 8 for r in ranks)
    k = (plan["model"], plan["domain"], h, w, "DIT", b, f, len(ranks), 0)
    expected = bytes_per_direction(k, left)
    assert t["remote_bytes_per_direction"] == expected
    if not cross(ranks):
        assert expected == 0 and all(not x.get("wire") for x in ranks.values())
        return 0
    totals = Counter()
    for r, p in ranks.items():
        v = p["wire"]
        assert v["calls"] == VIDEO[plan["model"]][0] * 6
        assert (
            v["tx"] == v["rx"]
            and v["tx"] * sum(j // 8 == r // 8 for j in ranks) == expected
        )
        totals[r // 8] += v["tx"]
    assert totals[0] == totals[1] == expected > 0
    return expected
