"""CPU invariant checks and optional 8-process Gloo/shm replay of sealed task lists."""

from collections import Counter
from datetime import timedelta
from tempfile import TemporaryDirectory
import os
import sys
import unittest

from device import adapter, deferred_builder
from physics import Graph, safe_cost, vae_work
from policy import Controller, schedule, verify, critical_path
from protocol import ARMS, HW, MODELS, REFERENCE, SP, RUNGS, keys, make_task, phase_key
from transport import Fences, broker_class, join_shm_tracker


class Checks(unittest.TestCase):
    def test_contract(self):
        for model in MODELS:
            self.assertTrue(all(MODELS[model][1] % s == 0 for s in SP[model]))
            for res in HW:
                design = list(keys(model, res, RUNGS))
                held = {k[2] for k, r in design if not k[-1] and "held" in r}
                self.assertTrue(held)
                for label, n in (("native", 2), ("cs", 3)):
                    for op in ("DIT", "VAE"):
                        selected = [k for k, r in design if label in r and k[0] == op]
                        self.assertEqual(len(selected), len(SP[model]) + n)
                        self.assertFalse(held & {k[2] for k in selected})
                        self.assertEqual(
                            sum(bool(k[-1]) for k in selected), int(label == "cs")
                        )
        import arm_order

        arm_order.validate(ARMS)
        rows = [schedule({"iter": i}) for i in range(10, 60)]
        self.assertEqual(len(Counter(rows)), 10)
        for slot in range(5):
            self.assertEqual(
                Counter(r[slot] for r in rows), Counter(dict.fromkeys(ARMS, 10))
            )
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a, b[::-1])

    def test_canonical(self):
        from canonical import inputs, provenance

        for res in HW:
            frames = set()
            for m in MODELS:
                frames.add(provenance(m, res)["frame_sha256"])
                rows = inputs(m, res)
                self.assertEqual([r["iter"] for r in rows], list(range(60)))
                self.assertEqual(rows[-1]["source_iter"], 60 if res == "1080p" else 59)
                self.assertEqual(len([r for r in rows if r["phase"] == "measure"]), 50)
                if m != "hunyuan_60l":
                    self.assertTrue(all(x[0] == 1 for r in rows for x in r["clips"]))
                k = list(keys(m, res, RUNGS))
                self.assertEqual(
                    {x for x, r in k if "native" in r},
                    {x for x, r in k if not x[-1] and "cs" in r},
                )
                self.assertEqual(
                    {(x[0], x[-1]) for x, r in k if "cs" in r and x[-1]},
                    {("VAE", 1650), ("DIT", 1350)},
                )
            self.assertEqual(len(frames), 1)
        self.assertEqual(SP["cogvideox_5b"], (1, 2, 3, 6))

    def test_branch(self):
        api = adapter(REFERENCE)
        deferred_builder(REFERENCE)
        for f, t in [(5, 2), (9, 2), (17, 3)]:
            key = ("VAE", 1, f, 64, 64, 1, 0)
            self.assertEqual(api.encoder_shape(make_task(key, 0, [0]))[2], t)
            self.assertGreater(vae_work(key), t)

    def test_backward(self):
        import torch

        api = adapter(REFERENCE)
        task = make_task(("DIT", 1, 9, 64, 64, 2), 0, [0, 1])
        x = torch.ones((1, 48, 2, 1, 1), dtype=torch.bfloat16, requires_grad=True)
        z = api.latent_tokens(x, task, 0, torch.ones((64, 48), dtype=x.dtype))
        z.float().square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad.norm() > 0)

    def test_guard(self):
        self.assertAlmostEqual(safe_cost(300, 340, 0.1, 15), 434)

        class Fake:
            reserve = {"DIT": 0.02}
            switch_ms = {"1": 15}

            @staticmethod
            def ceiling(key, first):
                return 2032

            @staticmethod
            def cost(key, first):
                if key[2] == 129:
                    return (700, 600)
                return (270, 100) if key[-1] else (250, 200)

        tasks = [
            make_task(("DIT", 1, f, 64, 64, 1), i, [int(i == 0)])
            for i, f in enumerate([129, 33, 33])
        ]
        warm = set(map(phase_key, tasks))
        g = Graph(tasks, Fake(), warm, [0, 1350])
        self.assertEqual(g.choose(), (0, 1350, 1350))
        self.assertFalse(any(Graph(tasks, Fake(), set(), [0, 1350]).choose()))
        Fake.reserve["DIT"] = 0.15
        g = Graph(tasks, Fake(), warm, [0, 1350])
        self.assertEqual(sum(bool(x) for x in g.choose()), 1)

        for sw in (None, 26, 200):
            Fake.switch_ms = {"1": sw}
            self.assertEqual(Graph(tasks, Fake(), warm, [0, 1350]).choose(), (0, 0, 0))
        Fake.switch_ms = {"1": 15}
        Fake.ceiling = lambda self, key, first: 1350
        self.assertFalse(any(Graph(tasks, Fake(), warm, [0, 1350]).choose()))

    def test_dependencies(self):
        from physics import edges

        t = [
            make_task(("DIT", 1, 65, 64, 64, 1), i, [r])
            for i, r in enumerate([0, 1, 1, 2])
        ]
        t[2]["dependencies"] = [t[0]["name"]]
        self.assertEqual(edges(t), [[], [], [0, 1], []])
        slack, ranks = critical_path(edges(t), [200, 100, 140, 230], t)
        self.assertEqual(slack, [0, 100, 0, 110])
        self.assertEqual(ranks, {0, 1})
        t[0]["dependencies"] = [t[2]["name"]]
        with self.assertRaises(ValueError):
            edges(t)

    def fixture(self):
        c = Controller()
        tasks = [
            make_task(("DIT", 1, f, 64, 64, 1), i, [i]) for i, f in enumerate([65, 129])
        ]
        c.warm[phase_key(tasks[0])] = 260.0
        g = dict(
            tasks=tasks,
            eligible=[True, False],
            clocks=[1650, 0],
            parents=[[], []],
            allowed_rungs=[[1500, 1650], []],
            switch_ms=[15, 15],
            boost_sm_mhz=[1970, 1970],
            prices=[
                {"0": (200, 180), "1650": (235, 120), "1500": (255, 75)},
                {"0": (600, 420)},
            ],
            reserve=[0.01, 0.01],
            boost={"T_ms": 600.0},
        )

        def obs(i, wall=610, wait=0, ms=250, long=600, sm=None, watts=900):
            plan = dict(iter=i, joint=g)
            offers = c.offer(plan, "Closed")
            ranks = []
            for r, active in enumerate([ms, long]):
                mhz = offers[r]["target_mhz"]
                phase = dict(
                    index=r,
                    start_ms=0,
                    end_ms=active,
                    active_ms=active,
                    cw_wait_ms=0 if r else wait,
                    reset_ms=0,
                    sm_mhz_end=mhz if sm is None else sm,
                    target_mhz=mhz,
                )
                ranks.append(
                    dict(
                        rank=r,
                        time_ms=wall,
                        energy_j=watts * wall / 1000,
                        phases=[phase],
                    )
                )
            return c.observe(plan, "Closed", offers, ranks)[0]

        return c, g, obs

    def test_feedback(self):
        for kw, why in [
            ({"wait": 16}, "clock_wait"),
            ({"ms": 145}, "short"),
            ({"ms": 600}, "critical"),
            ({"long": 270}, "low_slack"),
            ({"wall": 614}, "overshoot"),
            ({"sm": 1530}, "droop"),
        ]:
            c, g, obs = self.fixture()
            self.assertEqual(obs(10)["next_mhz"], 1650)
            q = obs(11, **kw)
            self.assertEqual(q["reason"], why)
            self.assertEqual(q["action"], "rollbacks_or_vetoes")
            self.assertEqual(q["next_mhz"], 0)
            follow = obs(12)
            self.assertEqual(follow["next_mhz"], 0)
            self.assertEqual(follow["action"], "rollbacks_or_vetoes")
            self.assertFalse(follow["rollback"])
            g["tasks"][0]["name"] = "1_33_64_64_r0_DIT"
            c.warm[phase_key(g["tasks"][0])] = 260.0
            self.assertEqual(
                c.offer(dict(iter=13, joint=g), "Closed")[0]["target_mhz"], 1650
            )

    def test_step_down_and_later_veto(self):
        c, g, obs = self.fixture()
        self.assertEqual(obs(10, watts=100)["reason"], "energy")
        self.assertEqual(obs(11)["reason"], "first_safe")
        q = obs(13)
        self.assertEqual(q["reason"], "step_down")
        self.assertTrue(q["net_j"] < 0 and q["transition_j"] > 0)
        self.assertEqual(
            c.offer(dict(iter=14, joint=g), "Closed")[0]["target_mhz"], 1500
        )
        g["boost"]["T_ms"] = 270.0
        g["prices"][1]["0"] = (270.0, 245.0)
        self.assertTrue(c.offer(dict(iter=14, joint=g), "Closed")[0]["step_blocked"])


def gloo(rank, path, planpath, limit):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    b = verify(planpath)
    plans = b["plans"][:limit]
    tasks = [plan[k]["tasks"] for plan in plans for k in ("native", "joint")]
    dist.init_process_group(
        "gloo", rank=rank, world_size=8, init_method=path, timeout=timedelta(seconds=45)
    )
    groups = {}
    for ranks in sorted({tuple(t["gpus"]) for dag in tasks for t in dag}):
        groups[ranks] = dist.new_group(list(ranks), backend="gloo")
    runtime = broker_class(REFERENCE)(
        "cpu", groups=groups, min_parallel_bytes=0, timeout=10.0
    )
    calls = Counter()
    for dag in tasks:
        dist.barrier()
        runtime.begin_iteration(dag)
        fence = Fences(dag, torch, dist, rank)
        local = [i for i, t in enumerate(dag) if rank in t["gpus"]]
        for j, i in enumerate(local):
            task = dag[i]
            runtime.schedule_prefetch([dag[x] for x in local[j + 1 :]])
            fence.before(i)
            payload = torch.full(
                (1, 48, 2, 3, 4), float(task["args"]["slot"] + 1), dtype=torch.bfloat16
            )
            if task["args"]["task_type"] == "VAE":
                runtime.publish_task(task["name"], {"latents": payload})
            else:
                item = runtime.get_dependency_data(
                    task["args"]["data_source_task"], task
                )
                assert torch.equal(payload, item["latents"])
            fence.complete(i)
        fence.drain()
        stats = runtime.end_iteration()
        for k in (
            "remote_get_count",
            "parallel_h2d_count",
            "prefetch_hits",
            "bytes_transferred",
        ):
            calls[k] += stats[k]
    rows = [None] * 8
    dist.all_gather_object(rows, calls)
    if rank == 0:
        print("CPU Gloo checks", len(tasks), dict(sum(rows, Counter())), flush=True)
    dist.barrier()
    runtime.close()
    join_shm_tracker()
    dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gloo":
        import torch.multiprocessing as mp

        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        with TemporaryDirectory() as tmp:
            mp.start_processes(
                gloo,
                args=("file://" + tmp + "/store", sys.argv[2], int(sys.argv[3])),
                nprocs=8,
                start_method="fork",
            )
    else:
        unittest.main()
