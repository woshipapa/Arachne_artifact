#!/usr/bin/env python3
"""Fresh R72 executor. --check/--dry-run are CPU only; --worker is explicit H100 torchrun.

The online H100 path uses the R67 Rank-0 async ClockDaemonClient.apply_delta
contract, without importing or modifying the live R67 executor. W=16 plans are
CPU-checkable projections; deployment needs an aligned 5090 kernel and daemon.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import faulthandler
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'common')]
import monotonic_r72 as core
import flexsp_d49_bubble_timers as d49
from flexsp_prearm_r62 import PreArm
from flexsp_closed_loop_l2_r68 import FlexSPClosedLoopL2
from iter_progress_logger_r75 import IterProgressLogger, record_flexsp

ARMS = core.ARMS
DAEMON_PATH = '/mnt/nvme_pool/yp/clockstrider_h100_atc07'
SUPPORT = {
    'flexsp_real_common.py':'910439be3b59afdda021110fe01a80cc3cca391cd9dab554cb386fd33c4b00f8',
    'flexsp_real_common_v2.py':'759add43724973115349c140a2fc71d81de7f751956ec670096e229848da261c',
    'flexsp_d49_bubble_timers.py':'657b054fa5aa689f2026991ef99271823962c0271c67feefdb6a73d56d975551',
    'flexsp_prearm_r62.py':'b734565e479bc0202121fb40e7a71c9c9c8ffd3f407b5e69a08ead0782788f6f',
}


def check_support():
    for name,digest in SUPPORT.items():
        core.require(core.sha(HERE/name)==digest,'runtime support drift: '+name)


def block_order(arms, cell_index):
    from random import Random
    labels=list(arms)
    Random('r72/persistent-blocks').shuffle(labels)
    offsets=(0,1,3,2) if len(arms)==4 else (0,1,4,2,3)
    order=[labels[(i+cell_index)%len(arms)] for i in offsets]
    return order if len(arms)%2==0 or cell_index%(2*len(arms))<len(arms) else order[::-1]


def targets(plan):
    ranks = {r:g['target_sm_mhz'] for g in plan['groups'] for r in g['ranks']}
    return tuple(ranks[r] for r in range(len(ranks)))


def validate_row(row, model, world):
    import build_flexsp_v2_sparse_d55 as d55
    import build_flexsp_monotonic_r72 as builder
    seqs = row['batch_seqs']
    core.require(len(seqs) == len(row['row_ids']) == world and
                 all(type(s) is int and 512 <= s <= 32768 and s % max(d55.widths(model)) == 0 for s in seqs),
                 'unscaled documents')
    for name in builder.ALL_ARMS:
        p = row[name]
        ids, ranks = [], []
        for g in p['groups']:
            w, f, slots = g['sp'], g['target_sm_mhz'], g['seq_ids']
            core.require(w in d55.widths(model) and len(ranks) % w == 0 and
                         g['ranks'] == list(range(len(ranks), len(ranks)+w)), 'SP alignment')
            core.require(type(f) is int and f in d55.frequencies(world) and
                         g['clock_lock_admitted'] is bool(f) and
                         (name not in ('Base','Stage1_Plan','N0') or f == 0), 'illegal clock')
            core.require(slots and all(type(i) is int and 0 <= i < world for i in slots) and
                         g['seqs'] == [seqs[i] for i in slots] and
                         g['row_ids'] == [row['row_ids'][i] for i in slots], 'document mapping')
            ranks.extend(g['ranks'])
            ids.extend(slots)
        core.require(ranks == sorted(ids) == list(range(world)), 'rank/slot coverage')
        t = p['t29']
        core.require(t['sum_L'] == sum(seqs) and t['sum_L2'] == sum(s*s for s in seqs)
                     and t['n_seqs'] == world and t['flop_r'] == t['sum_L_ratio'] == t['sum_L2_ratio'] == 1.,
                     'FLOP_r != 1')
        for view in ('forecast','oracle'):
            core.require(set(p[view]) == set(core.METRICS) and all(math.isfinite(x) and x >= 0 for x in p[view].values())
                         and p[view]['T_ms'] > 0 and p[view]['E_j'] > 0, 'invalid cost')
    base, first, joint, closed = (row[a] for a in ARMS)
    core.require(core.weak(first['forecast'], base['forecast']), 'Stage1 regression')
    if row['guard']['stage2_abstained']:
        core.require(joint == first and not row['guard']['stage2_strict'], 'fallback drift')
    else:
        core.require(row['guard']['stage2_strict'] and core.strict(joint['forecast'], base['forecast'],
                     first['forecast'], row['guard']['energy_guard_frac']), 'Stage2 monotonic guard')
    core.require({k:v for k,v in closed.items() if k != 'closed_loop'} == joint and
                 closed['closed_loop'] == core.hook_config('flexsp', world), 'Stage3 hook/layout drift')
    core.require(row['prime_shapes'] == builder.prime_shapes({a:row[a] for a in builder.ALL_ARMS}), 'priming union')


def verify_bundle(directory):
    import build_flexsp_monotonic_r72 as builder
    import build_flexsp_v2_sparse_d55 as d55
    check_support()
    plan, report = core.load_bundle(directory)
    world = plan['world_size']
    core.require(world in (8,16) and plan['schema'] == 'flexsp-monotonic-r72-v1' and
                 tuple(plan['arms']) == builder.ALL_ARMS and plan['primary'] == 'Base' and
                 plan['baseline_name'] == 'ND_C' and plan['warmup'] == 10 and plan['measured'] == 50 and
                 plan['scaling_factor'] == 1 and plan['upstream_sha256'] == d55.SOLVER_SHA and
                 plan['source_sha256'] == d55.TAPES[world] and set(plan['models']) == set(d55.MODELS), 'R72 metadata')
    core.anchor_sets(plan['baseline_anchors'], plan['cs_anchors'], builder.HELD[world])
    core.require(plan['heldout_lengths'] == list(builder.HELD[world]) and
                 plan['stage3_hook'] == core.hook_config('flexsp', world), 'heldout/hook config')
    contract = plan['baseline_contract']
    core.require(contract['LPT'] is contract['knots'] is contract['DVFS'] is False and
                 contract['intercept'] == 'cost_model.py:17', 'baseline enhancement')
    for model in d55.MODELS:
        expected_base = {(w,0,s) for w in d55.widths(model) for s in plan['baseline_anchors']}
        expected_cs = {(w,f,s) for w in d55.widths(model) for f in d55.frequencies(world) for s in plan['cs_anchors']}
        core.require({tuple(k) for k in report['fits']['baseline_keys'][model]} == expected_base and
                     {tuple(k) for k in report['fits']['cs_keys'][model]} == expected_cs, 'fit anchor leak')
    for (model, ds), tape in d55.traces(world).items():
        core.require(set(plan['models'][model]['datasets']) == set(d55.CORPORA), 'corpora')
        rows = plan['models'][model]['datasets'][ds]['iters']
        core.require(len(rows) == 60, 'D46 count')
        for r, src in zip(rows, tape, strict=True):
            core.require(all(r[k] == v for k,v in src.items()), 'tape drift')
            validate_row(r, model, world)
        if ds == 'balanced':
            for arm in ARMS[1:]:
                core.require(core.changes(rows[10:], arm)['k'] == 0, 'balanced placement flips')
        core.require(core.summarize(rows) == report['cells'][model+'/'+ds], 'summary mismatch')
    return plan, report


def dry_run(plan, include_n0=False):
    arms = ARMS + (('N0',) if include_n0 else ())
    counts = {a:dict(warmup=0, measure=0) for a in arms}
    for model in plan['models'].values():
        for cell in model['datasets'].values():
            for row in cell['iters']:
                for a in arms:
                    counts[a]['warmup' if row['warmup'] else 'measure'] += 1
    return dict(dry_run=True, gpu_executed=False, world_size=plan['world_size'], counts=counts,
                FLOP_r=1., hook=plan['stage3_hook'],
                runtime_supported=plan['world_size'] == 8, hardware_validated=False,
                warning=plan['warning'])


class Gates(PreArm):
    """Persistent delta-only writer; setup/reset stays outside the timed window."""
    persistent = True

    def __init__(self, *args):
        super().__init__(*args)
        self.prev_vector = [0]*self.world
        self.setup = []

    def gather(self, value):
        peers = [None]*self.world
        self.dist.all_gather_object(peers, value, group=self.gloo)
        return peers

    def reset(self):
        changed = [bool(f) for f in self.prev_vector]
        elapsed = 0.
        if any(changed):
            start = time.perf_counter()
            if self.rank == 0:
                self.clock.reset_all(also_smi=False)
            elapsed = self.gather((time.perf_counter()-start)*1000)[0]
        self.prev_vector = [0]*self.world
        self.setup.append(dict(clock_writes=sum(changed), cw_wait_ms=elapsed))
        self.dist.barrier(group=self.gloo)

    def prime(self, rows, replay):
        self.reset()
        shapes = sorted({(g['sp'],g['s_full'],tuple(g['ranks'])) for r in rows
                         for g in r['prime_shapes'] if self.rank in g['ranks']})
        with self.torch.random.fork_rng(devices=[self.device]):
            for w,s,ranks in shapes:
                replay(w,s,ranks)
        self.torch.cuda.synchronize()
        self.dist.barrier(group=self.gloo)
        return self.gather(dict(shapes=shapes))


def measure_vector(gates, timer, sampler, plan, work, pool, vector):
    """R67 seam: Rank 0 async apply_delta, one existing step fence, one gather."""
    g = gates
    core.require(len(vector) == g.world, 'rank target vector')
    target = vector[g.rank]
    g.dist.barrier(group=g.gloo)
    read = g.nv.nvmlDeviceGetTotalEnergyConsumption
    e0 = read(g.handle)
    t0 = time.monotonic()
    sampler.start()
    pending = None
    try:
        delta = {i:f for i,f in enumerate(vector) if f != g.prev_vector[i]}
        writes = int(target != g.prev_vector[g.rank])
        if g.rank == 0 and delta:
            pending = pool.submit(g.clock.rpc, {'op':'apply_delta','plan':{str(k):int(v) for k,v in delta.items()}})
        g.prev_vector = list(vector)
        timer.start()
        work(plan)
        local = time.monotonic()-t0
        g.dist.barrier(group=g.gloo)
        wall = time.monotonic()-t0
        energy = (read(g.handle)-e0)/1000
    finally:
        telemetry = sampler.stop()
        if pending is not None:
            pending.result()  # Clock daemon errors fail the worker, never disappear.
    core.require(energy > 0, 'invalid NVML window')
    times = timer.read_after_barrier(local, wall, cw_wait_ms=0.)
    return g.gather(dict(timer=times,joules=energy,target_sm_mhz=target,clock_writes=writes,telemetry=telemetry))


def measure_closed_loop(hook, row, gates, timer, sampler, work, pool):
    """Use R68 targets/observe directly, so the live R67 module is never imported."""
    plan = row['Stage2_JointDVFS']
    fallback = row['guard']['stage2_abstained']
    if fallback:
        hook.previous.clear()
    vector = targets(plan) if fallback else hook.targets(plan['groups'], row['iter'])
    records = measure_vector(gates, timer, sampler, plan, work, pool, vector)
    bubble = d49.iteration(row['iter'], [r['timer'] for r in records], plan['groups'])
    if fallback:
        hook.index, events = row['iter'], None
    else:
        events = hook.observe(plan['groups'], bubble)
    return records, bubble, events


def teardown(clock, nv, dist, *, failed):
    try:
        if clock is not None:
            clock.reset_all(also_smi=True)
    finally:
        nv.nvmlShutdown()
        if not failed:
            dist.destroy_process_group()


def process_groups(plan, arms):
    groups = set()
    for model in plan['models'].values():
        for cell in model['datasets'].values():
            for row in cell['iters']:
                for arm in arms:
                    gs = row[arm]['groups']
                    groups.update(tuple(g['ranks']) for g in gs)
                    if len(gs) > 1:
                        groups.add(tuple(g['ranks'][0] for g in gs))
    return sorted(groups)


def run_model(spec, datasets, gates, cache, fc, checkpoint, pool, arms, closed_loop, first_cell=0, progress=None):
    torch, rank = gates.torch, gates.rank
    if rank==0 and progress is not None:
        progress.set_context(cell=spec[0]+'/setup',arm='setup',iter=None)
    _, label, depth, dim, inter, heads, kv = spec
    timer = d49.RankTimer(torch.cuda.Event)
    torch.manual_seed(2027)
    layers = torch.nn.ModuleList([fc.TrueUlyssesGQABlock(dim,inter,heads,kv,timer) for _ in range(depth)]).to(gates.device,torch.bfloat16).train()
    opt = torch.optim.SGD(layers.parameters(),lr=1e-6)
    count = sum(p.requires_grad for p in layers.parameters())
    def sequence(blocks, sp, length, ranks):
        x = (torch.randn((1,length//sp,dim),device=gates.device,dtype=torch.bfloat16)*.02).requires_grad_(True)
        for block in blocks:
            x = checkpoint(block,x,cache[ranks],sp,use_reentrant=False)
        x.float().pow(2).mean().backward()
    def mine(p):
        return next(g for g in p['groups'] if rank in g['ranks'])
    def prime(sp,length,ranks):
        core.require(not timer.enabled,'priming inside timer')
        opt.zero_grad(set_to_none=True)
        sequence([layers[0]],sp,length,ranks)
        opt.zero_grad(set_to_none=True)
    def step(p):
        group = mine(p)
        leaders = tuple(g['ranks'][0] for g in p['groups'])
        dp = cache[leaders] if len(leaders)>1 and rank in leaders else None
        opt.zero_grad(set_to_none=True)
        for length in group['seqs']:
            timer.mark('active_ms')
            sequence(layers,group['sp'],length,tuple(group['ranks']))
            timer.mark('dag_handoff_ms')
        timer.mark('active_ms')
        fc.sync_dp_grad_payload(layers,dp,timer)
        opt.step()
        timer.mark('dag_handoff_ms')
        torch.cuda.synchronize()
    results = {}
    for cell_index,(ds, cell) in enumerate(datasets.items(),first_cell):
        rows = cell['iters']
        gates.setup.clear()
        gates.reset()
        cell_name=spec[0]+'/'+ds
        for row in rows[:10]:
            for a in arms:
                if rank==0 and progress is not None:
                    progress.set_context(cell=cell_name,arm=a,iter=row['iter'])
                step(row[a])
                if rank==0:
                    record_flexsp(progress,cell_name,a,row)
        priming = gates.prime(rows[10:],prime)
        out = {}
        # Separate persistent blocks; hook history is scoped to this cell/block.
        for arm in block_order(arms,cell_index):
            confirmations, elapsed = gates.confirm()
            hook = FlexSPClosedLoopL2(gates.world)
            samples = []
            for row in rows[10:]:
                p = row[arm]
                if rank==0 and progress is not None:
                    progress.set_context(cell=cell_name,arm=arm,iter=row['iter'])
                timer.prepare(mine(p),p['groups'],rank,depth,count)
                sampler = fc._NvmlSampler(gates.handle)
                if arm == 'Stage3_ClosedLoop' and closed_loop:
                    records,bubble,feedback = measure_closed_loop(hook,row,gates,timer,sampler,step,pool)
                else:
                    records = measure_vector(gates,timer,sampler,p,step,pool,targets(p))
                    bubble = d49.iteration(row['iter'],[r['timer'] for r in records],p['groups'])
                    feedback = None
                if rank == 0:
                    # The measurement helper has completed its final barrier, NVML
                    # read, timer read and gather before any progress I/O occurs.
                    record_flexsp(progress,cell_name,arm,row,records=records,bubble=bubble)
                    samples.append(dict(index=row['iter'],ranks=records,d49=bubble,feedback=feedback,FLOP_r=p['t29']['flop_r']))
            out[arm] = dict(samples=samples,confirmation=confirmations,confirmation_s=elapsed)
            gates.reset()
        if rank == 0:
            results[ds] = dict(arms=out,priming=priming,setup=list(gates.setup))
    return dict(label=label,layers=depth,d=dim,datasets=results)


def verify_staged_bundle(bundle, expected_sha):
    """Worker-side admission uses the digest admitted by CPU --check.

    Archived absolute provenance paths belong to the CPU checkout. They are not
    dereferenced by a staged worker; local runtime modules are pinned separately.
    """
    check_support()
    core.require(expected_sha and core.sha(bundle/'plans.json')==expected_sha,'staged plan digest mismatch')
    lines=(bundle/'SHA256SUMS').read_text().splitlines()
    names=set()
    for line in lines:
        digest,name=line.split('  ')
        core.require(name in ('plans.json','summary.json') and name not in names,'staged manifest')
        core.require(core.sha(bundle/name)==digest,'staged bundle digest mismatch')
        names.add(name)
    core.require(names=={'plans.json','summary.json'},'staged manifest cardinality')
    plan,report=core.read(bundle/'plans.json'),core.read(bundle/'summary.json')
    core.require(report['plans_sha256']==expected_sha and plan['schema']=='flexsp-monotonic-r72-v1'
                 and plan['world_size']==8 and plan['warmup']==10 and plan['measured']==50,
                 'staged plan metadata')
    import build_flexsp_monotonic_r72 as builder
    core.require(tuple(plan['arms'])==builder.ALL_ARMS and set(plan['models'])==set(builder.d55.MODELS),'staged arms/models')
    for model,spec in plan['models'].items():
        core.require(set(spec['datasets'])==set(builder.d55.CORPORA),'staged corpora')
        for cell in spec['datasets'].values():
            core.require([r['iter'] for r in cell['iters']]==list(range(60)),'staged D46 IDs')
            for row in cell['iters']:
                validate_row(row,model,8)
    return plan


def worker(plan, bundle, output, include_n0=False, closed_loop=False):
    rank=int(os.environ.get('RANK','0'))
    with IterProgressLogger(Path(output).parent/'iter_progress.jsonl',rank=rank,suite='flexsp',
                            world_size=plan['world_size'],warmup_iters=plan['warmup'],measured_iters=plan['measured']) as progress:
        return _worker(plan,bundle,output,include_n0,closed_loop,progress)


def _worker(plan, bundle, output, include_n0=False, closed_loop=False, progress=None):
    # Only explicit --worker imports device libraries. No SSH/launcher behavior.
    core.require(plan['world_size'] == 8, '5090 runtime needs aligned R69 kernel/daemon; CPU projection only')
    core.require(not output.exists(), 'use a fresh result path')
    import pynvml as nv
    import torch
    import torch.distributed as dist
    from torch.utils.checkpoint import checkpoint
    import flexsp_real_common_v2 as fc
    rank = int(os.environ['RANK'])
    core.require(rank == int(os.environ['LOCAL_RANK']) and int(os.environ['WORLD_SIZE']) == 8
                 and torch.cuda.device_count() == 8, 'exclusive H100 8-rank node required')
    torch.cuda.set_device(rank)
    dev = torch.device(f'cuda:{rank}')
    dist.init_process_group(backend='nccl',device_id=dev)
    nv.nvmlInit()
    clock, failed = None, False
    faulthandler.enable()
    faulthandler.dump_traceback_later(180,repeat=True)
    try:
        gloo = dist.new_group(backend='gloo')
        handle = nv.nvmlDeviceGetHandleByIndex(rank)
        props = torch.cuda.get_device_properties(rank)
        uuid = nv.nvmlDeviceGetUUID(handle)
        if isinstance(uuid,bytes):
            uuid = uuid.decode()
        core.require('H100' in props.name and str(props.uuid).removeprefix('GPU-') == uuid.removeprefix('GPU-'), 'CUDA/NVML mismatch')
        if rank == 0:
            sys.path.insert(0,DAEMON_PATH)
            from clockstrider_h100_common import ClockDaemonClient
            clock = ClockDaemonClient()
        gates = Gates(torch,nv,handle,dist,gloo,rank,8,dev,clock)
        gates.calibrate()
        arms = ARMS + (('N0',) if include_n0 else ())
        cache = {r:dist.new_group(list(r)) for r in process_groups(plan,arms)}
        faulthandler.cancel_dump_traceback_later()
        result = dict(schema='flexsp-monotonic-r72-measured-v1',world_size=8,arms=arms,
                      plans_sha256=core.sha(bundle/'plans.json'),closed_loop_enabled=closed_loop,models={})
        with ThreadPoolExecutor(1) as pool:
            for model_index,spec in enumerate(fc.LLM_SPECS):
                result['models'][spec[0]] = run_model(spec,plan['models'][spec[0]]['datasets'],gates,cache,fc,checkpoint,pool,arms,closed_loop,4*model_index,progress)
                gc.collect()
                torch.cuda.empty_cache()
        if rank == 0:
            core.write(output,result)
    except BaseException as error:
        failed = True
        if progress is not None:
            progress.error_preserving_exception(error)
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        teardown(clock,nv,dist,failed=failed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',type=Path)
    ap.add_argument('--bundle',type=Path)
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--worker',action='store_true')
    ap.add_argument('--closed-loop-l2',action='store_true')
    ap.add_argument('--include-n0',action='store_true')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--expected-plans-sha256')
    args = ap.parse_args(argv)
    bundle = args.check or args.bundle
    core.require(bundle is not None and not (args.check and args.worker), 'provide --check BUNDLE or --bundle BUNDLE')
    if args.worker:
        core.require(args.output is not None and not args.dry_run, 'worker needs fresh --output, no --dry-run')
        plan=verify_staged_bundle(bundle,args.expected_plans_sha256)
        return worker(plan,bundle,args.output,args.include_n0,args.closed_loop_l2)
    plan, report = verify_bundle(bundle)
    result = dry_run(plan,args.include_n0)
    result['check'] = 'PASS'
    print(json.dumps(result,sort_keys=True))

if __name__ == '__main__':
    main()
