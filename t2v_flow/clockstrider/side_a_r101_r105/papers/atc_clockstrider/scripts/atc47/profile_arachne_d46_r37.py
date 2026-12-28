#!/usr/bin/env python3
"""Allocated-run helper for R37. Default invocation validates the cell entirely on CPU."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_hunyuan_aligned_arachne_d46_r37 as g


def requests(manifest, cell):
    spec = json.loads(manifest.read_text())
    g.require(spec['contract_sha256'] == g.fingerprint(), 'replay source drift')
    item = spec['cells'][cell]
    world = item['world']
    model = cell.split('__')[1]
    g.require(cell.startswith(g.DEVICES[world]+'__') and model in g.WIDTHS, 'unknown hardware/model')
    stage = json.loads((manifest.parent/'aligned_traces'/(cell+'.json')).read_text())
    g.require(stage['stage'] == cell.split('__', 1)[1] and stage['world_size'] == world and
              stage['sps'] == g.WIDTHS[model], 'wrong trace or search domain')
    # The standalone builder has both Wan21 variants. This does not relax R9's
    # explicit replay block for 16-rank Wan1.3B or assign it a Native predictor.
    if g.supported(world, model):
        contract = g.d.config_for(stage)['arms']['native']['space']
    else:
        contract = g.d.r9.contract_for(model, 8, g.WIDTHS[model])['space']
        contract['vae_model'] = g.d.r9.contract_for(g.HY, world, [2])['space']['vae_model']
    g.require(all(g.mode(world)[field] == contract[field] for field in ('vae_model','recompute','vae_pass','precision')),
              'R16 mode changed')
    wanted = [tuple(group[k] for k in g.KEY[:-1])+(mhz,) for group in item['keys'] for mhz in group['missing_mhz']]
    g.require(len(wanted) == len(set(wanted)) == item['missing'] and set(wanted) <= set(g.all_keys(stage)), 'bad request')
    return world, model, sorted(wanted, key=lambda key: (key[-2], key[-1], key[4], key[5]*key[6], key[6]))


def measure(torch, dist, nv, handle, dev, rank, world, key, forward):
    sp = key[7]
    active = rank < sp
    def barrier():
        dist.barrier()
        torch.cuda.synchronize(dev)
    def energy():
        return nv.nvmlDeviceGetTotalEnergyConsumption(handle)
    torch.cuda.reset_peak_memory_stats(dev)
    if active:
        forward()
    barrier()
    # Sum only synchronized operation windows. Collective control traffic is unbilled.
    elapsed = delta = calls = 0
    batch = 1
    while True:
        if active:
            e0 = energy()
            start = time.perf_counter()
            for _ in range(batch):
                forward()
            torch.cuda.synchronize(dev)
            elapsed += (time.perf_counter()-start)*1000
            delta += energy()-e0
        calls += batch
        windows = [None]*world
        dist.all_gather_object(windows, elapsed)
        shortest = min(windows[:sp])
        if shortest >= 500:
            break
        g.require(shortest > 0, 'invalid sample duration')
        batch = max(1, math.ceil((500-shortest)*calls/shortest))
    barrier()
    mem = nv.nvmlDeviceGetMemoryInfo(handle)
    record = dict(rank=rank, ms=elapsed, samples=calls, energy_mj=delta,
                  peak=torch.cuda.max_memory_reserved(dev), used=mem.used, capacity=mem.total)
    ranks = [None]*world
    dist.all_gather_object(ranks, record)
    members = ranks[:sp]
    g.require(all(r['samples'] == members[0]['samples'] for r in members), 'unsynchronized sample count')
    n = members[0]['samples']
    peak = max(r['peak'] for r in members)
    result = dict(zip(g.KEY, key), world=world, hardware=g.DEVICES[world], source='R37.full_depth',
                  contract_sha256=g.fingerprint(), mode=g.mode(world),
                  samples=n, ranks=list(range(sp)), ms=max(r['ms'] for r in members)/n,
                  energy_j=sum(r['energy_mj'] for r in members)/1000/n,
                  window_ms=min(r['ms'] for r in members), peak_reserved=peak,
                  max_used=max(peak, max(r['used'] for r in members)), capacity=min(r['capacity'] for r in members),
                  clock_ack=True, oom=False, flop_ratio=1.0)
    g.validate_price(result,world,key)
    return result


def execute(world, model, keys, out):
    # Imported only on an explicitly allocated, future --execute run.
    import torch
    import torch.distributed as dist
    import pynvml as nv
    import arachne_d46_worker as worker
    from arachne_d46_models import build
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    g.require(int(os.environ['WORLD_SIZE']) == world and rank % 8 == local, 'expected 8 ranks per node')
    torch.cuda.set_device(local)
    dev = torch.device('cuda', local)
    g.require(g.d.DEVICES[world] in torch.cuda.get_device_name(dev), 'device mismatch')
    dist.init_process_group('nccl', device_id=dev, timeout=timedelta(minutes=5))
    nv.nvmlInit()
    write = None
    try:
        uuid = str(torch.cuda.get_device_properties(dev).uuid)
        handle = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith('GPU-') else 'GPU-'+uuid)
        write = worker.clock_device(world, nv.nvmlDeviceGetIndex(handle), nv, handle)
        heads = g.d.r9.MODELS[model][1]
        tasks = [dict(gpus=list(range(sp)), args=dict(task_type='DIT')) for sp in sorted({k[7] for k in keys})]
        pairs = [(None,dict(arms={'native':dict(tasks=tasks)}))]
        cache = {group:dist.new_group(list(group)) for group in worker.groups(pairs,heads)}
        vae, mod, dit, geometry = build(model,world,dev,cache,False)
        g.require(geometry == g.d.r9.MODELS[model], 'wrong builder geometry')
        if world == 8:
            grad = worker.v4._MicroGradBuffer(mod.parameters(),torch)
            reset, flush = grad.begin_iter, grad.flush_micro_grads
        else:
            from rtx5090_n16_atc48_exec_ga_dags import _CpuGradAccumulator
            grad = _CpuGradAccumulator(mod.parameters(),use_hooks=True)
            reset, flush = grad.reset, grad.flush
        for key in keys:
            _, _, h, w, op, b, f, sp, freq = key
            frames = (f+3)//4
            def run():
                if op == 'DIT':
                    reset()
                    dit(b,math.ceil(frames*(h//16)*(w//16)/sp),list(range(sp)),rank)
                    flush()
                else:
                    x = torch.randn((b,12,math.ceil(frames/sp),h//8,w//8),device=dev,dtype=torch.bfloat16)*.02
                    with torch.no_grad():
                        vae(x)
            write(g.d.target(world, freq))
            dist.barrier()
            result = measure(torch,dist,nv,handle,dev,rank,world,key,run)
            if rank == 0:
                with out.open('a') as stream:
                    stream.write(json.dumps(result, allow_nan=False, sort_keys=True)+'\n')
    finally:
        try:
            if write is not None:
                write(0)
        finally:
            nv.nvmlShutdown()
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--cell',required=True)
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--execute',action='store_true')
    args = p.parse_args()
    world, model, keys = requests(args.manifest,args.cell)
    if not args.execute:
        print(json.dumps(dict(cell=args.cell,required_calls=len(keys),gpu_executed=False)))
        return
    g.require(args.out_dir is not None and args.out_dir.is_dir(), 'supply a fresh profile directory')
    out = args.out_dir.resolve()/(args.cell+'.jsonl')
    g.require(not out.is_relative_to(g.R31.parent.resolve()) and not out.exists(), 'refuse existing output or R31')
    execute(world,model,keys,out)


if __name__ == '__main__':
    main()
