#!/usr/bin/env python3
"""CPU-only canonical Arachne D57 builder; missing R45 knots remain explicit.

Fresh equal-seed upstream GA searches; typical Boost-only predictor vs sparse
physics. R45 validation rows never enter training or action selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from functools import lru_cache
import copy
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'common')]
import monotonic_r72 as core
import arachne_sparse_d55_r70 as sparse
import arachne_closed_loop_l2_r68 as feedback

g, r45, r37, r9, d = sparse.g, sparse.r45, sparse.r37, sparse.r9, sparse.d
MODELS = ('wan21_1_3b','cogvideox_5b','hunyuan_60l')
RESOLUTIONS = ('360p','720p','1080p')
ARMS = core.ARMS
NOTES = HERE.parents[2]/'icml27_clockstrider/notes'
DEFAULT_PROFILES = {8: NOTES/'r61_evidence/h100_all/r45_merged_h100.jsonl',
                    16: NOTES/'r61_evidence/5090/r45_merged_5090.jsonl'}


def scope(include_wan22=False):
    return MODELS + (('wan22_5b',) if include_wan22 else ())


def anchor_design(stage, resolution):
    """R45 sparse slices, chosen from the protocol frame grid, never from costs.

    Baseline: first three frames at primary SP + middle-frame width slice, Boost.
    CS: first/middle/last primary-SP frames + middle-frame width slice at Boost,
    and one middle-frame low-frequency primary knot. Separate per operation/B.
    """
    model = stage['stage'].split('__')[0]
    frames = r45.STAGES[resolution][2]
    mid = frames[(len(frames)-1)//2]
    typical, spanning = set(frames[:3]), {frames[0],mid,frames[-1]}
    held = set(frames)-typical-spanning
    core.require(held and not (typical|spanning)&held, 'frame anchor overlap')
    primary, peak = (3 if model == 'cogvideox_5b' else 4), r37.GRIDS[stage['world_size']][0]
    baseline, cs = [], []
    for key in r37.all_keys(stage):
        *_, f, sp, mhz = key
        if mhz == peak and ((sp == primary and f in typical) or f == mid):
            baseline.append(key)
        if (mhz == peak and ((sp == primary and f in spanning) or f == mid)
            or sp == primary and f == mid and mhz == r37.grid(stage['world_size'],key[4])[-1]):
            cs.append(key)
    return dict(baseline=sorted(set(baseline)), cs=sorted(set(cs)), held_frames=sorted(held),
                typical_frames=sorted(typical), cs_frames=sorted(spanning), primary_sp=primary)


def load_profiles(paths, world):
    """Validate R61 merge receipts, including resets and per-window work tags."""
    events, report, _ = sparse.r61.merge(g.streams(paths))
    header, *rows, end = events
    hw = 'h100_8g' if world == 8 else 'rtx5090_16g'
    core.require(header['hardware'] == hw and header['design'] == 'pilot' and end['reset_ack'] is True,
                 'wrong/unreset R45 pilot')
    core.require(not header['tags']['DIT']['cpu_offload'], 'offload profile needs a separate matched contract')
    data, rejected = {}, []
    for row in rows:
        key = tuple(row[k] for k in r45.KEY)
        if row['status'] == 'ok':
            data[key] = g.measurement(row)
        else:
            rejected.append(dict(key=key,status=row['status']))
    return data, dict(merge=report,rejected=rejected)


def feature(key, world):
    if world == 8:
        return sparse._features(key)
    # Identical workload terms, with platform peak, bandwidth and link rates.
    ref = key[:-1]+((key[-1] or 2850),)
    x = sparse._features(ref)
    return x[0], x[1]*(989/209.5)*(2850/sparse.BOOST), x[2]*(3.35/1.792), x[3]*(450/32)


class Physics:
    """Inclusive residual/transfer and watts fits from isolated sparse knots."""
    def __init__(self, train, world):
        self.world, self.fits = world, {}
        peak = r37.GRIDS[world][0] or 2850
        for op in ('DIT','VAE'):
            keys = [k for k in train if k[4] == op]
            core.require(keys, 'missing operation anchors')
            for phase in train[keys[0]]:
                parts = [train[k][phase] for k in keys]
                x = [feature(k,world) for k in keys]
                timing = sparse._regress(x,[p['residual_ms'] for p in parts])
                transfers = {name:statistics.median(p[name] for p in parts) for name in parts[0]
                             if name not in ('energy_j','residual_ms')}
                def power_x(key,row):
                    terms = timing*row
                    total = math.fsum(terms)
                    return 1.,terms[1]/total*((key[-1] or peak)/peak)**3,terms[2]/total,terms[3]/total
                watts = [1000*p['energy_j']/(g.totals(p)['ms']*k[7]) for k,p in zip(keys,parts)]
                power = sparse._regress([power_x(k,row) for k,row in zip(keys,x)],watts)
                self.fits[op,phase] = timing,transfers,power

    def predict(self,key):
        peak, tdp = (r37.GRIDS[self.world][0] or 2850), (700. if self.world == 8 else 575.)
        parts = {}
        for (op,phase),(timing,transfers,power) in self.fits.items():
            if op != key[4]:
                continue
            terms = timing*feature(key,self.world)
            total = math.fsum(terms)
            watts = min(tdp, math.fsum(power*(1.,terms[1]/total*((key[-1] or peak)/peak)**3,
                                               terms[2]/total,terms[3]/total)))
            ms = total+math.fsum(transfers.values())
            core.require(ms>0 and watts>0,'nonpositive physics fit')
            parts[phase] = dict(transfers,residual_ms=total,energy_j=ms*watts*key[7]/1000)
        return dict(provenance='r72_sparse_physics',parts=parts,**g.totals(parts['steady']))

    def idle(self):
        watts = statistics.mean(float(p[0]) for _,_,p in self.fits.values())
        return {f:min(700. if self.world == 8 else 575.,watts) for f in r37.GRIDS[self.world]}


def native_predict(native,key):
    model,_,h,w,op,b,f,sp,_ = key
    seconds = (native[0].predict(bs=b,frame=f,h=h,w=w,sp=sp,layers=r9.MODELS[model][0]) if op == 'DIT'
               else native[1].predict(bs=b,f=f,h=h,w=w,sp=sp))
    value = float(seconds)*1000
    core.require(math.isfinite(value) and value>0, 'nonpositive upstream typical-extrapolation price')
    return value


def fit_models(baseline,cs,world):
    # No locked frequency, energy, CS weights or validation rows cross to Native.
    peak = r37.GRIDS[world][0]
    core.require(all(k[-1] == peak for k in baseline), 'locked knot in baseline')
    blind = sorted((op,b,f,h,w,sp,g.totals(parts['steady'])['ms'])
                   for (_,_,h,w,op,b,f,sp,_),parts in baseline.items())
    native = sparse.fit_native(blind)
    return native,Physics(cs,world)


def price_function(stage,native,physics):
    model,world = stage['stage'].split('__')[0],stage['world_size']
    peak = r37.GRIDS[world][0]
    @lru_cache(None)
    def pair(op,b,f,h,w,sp):
        key = (model,'unused',h,w,op,b,f,sp,peak)
        return native_predict(native,key)/1000,physics.predict(key)['ms']/1000
    def prices(row):
        genes = {a:[] for a in r9.ARMS}
        clocks = {}
        for i,((b,f),ident) in enumerate(zip(row['clips'],r9.dataset_ids(row),strict=True)):
            for a in genes:
                genes[a].append(dict(task_id=i,dataset_id=ident,dit=[],vae=[]))
            for op in ('DIT','VAE'):
                for sp in stage['sps']:
                    n,c = pair(op,b,f,row['h'],row['w'],sp)
                    genes['native'][i][op.lower()].append([sp,n])
                    genes['cs'][i][op.lower()].append([sp,c])
                    clocks[i,op,sp] = 0  # Stage1 is strictly Boost, no DVFS objective.
        return genes,clocks
    return prices


def graph_score(tasks,lookup,world,idle):
    """Frozen DAG + per-rank resource edges, inclusive costs and idle tails."""
    dag = d.v4._Dag(tasks,world)
    last = [0.]*world
    ends,active,energy,seen = {},0.,0.,set()
    for t in dag.ordered:
        args = t['args']
        b,f,w,h = map(int,t['name'].split('_')[:4])
        first = len(set(t['gpus'])-seen)/len(t['gpus']) if args['task_type']=='DIT' else 0.
        if args['task_type']=='DIT':
            seen.update(t['gpus'])
        ms,joules = lookup(args['task_type'],args['sp'],(b,f,h,w),args['target_sm_mhz'],first)
        start = max([ends[x] for x in t.get('dependencies',[])] + [last[r] for r in t['gpus']])
        end = start+ms
        for r in t['gpus']:
            energy += (start-last[r])*idle/1000
            last[r] = end
        ends[t['name']] = end
        active += len(t['gpus'])*ms
        energy += joules
    wall = max(last)
    energy += sum(wall-x for x in last)*idle/1000
    return dict(T_ms=wall,E_j=energy,B_gpu_s=max(0.,(world*wall-active)/1000))


def materialize(tasks,physics,world):
    def lookup(op,sp,q,f,first):
        b,frames,h,w = q
        # Closure's model is supplied as a physics attribute by the caller.
        peak = r37.GRIDS[world][0]
        value = physics.predict((physics.model,'unused',h,w,op,b,frames,sp,f or peak))
        seconds,joules = g.phase_cost(value,first)
        return seconds*1000,joules
    p = dict(tasks=copy.deepcopy(tasks))
    idle = statistics.mean(physics.idle().values())
    p['forecast'] = graph_score(p['tasks'],lookup,world,idle)
    return p


def joint_candidates(base,first,physics,world):
    """Enumerate persistent per-rank targets on both frozen GA placements.

    Coordinate descent on gang tasks keeps targets identical for all SP peers;
    ranks retain the requested target until their next admitted task. No reset
    surcharge is invented. Only sparse predictions are consulted.
    """
    candidates = []
    rungs = feedback.RUNGS[world]
    for source in (base,first):
        current = copy.deepcopy(source)
        candidates.append(current)
        for _ in range(2):
            changed = False
            for i,t in enumerate(current['tasks']):
                options = []
                available = rungs if t['args']['task_type']=='DIT' else (0,1650)
                for f in available:
                    tasks = copy.deepcopy(current['tasks'])
                    tasks[i]['args']['target_sm_mhz'] = f
                    a = tasks[i]['args']
                    peak = r37.GRIDS[world][0]
                    b,frames,w,h = map(int,tasks[i]['name'].split('_')[:4])
                    costs = [physics.predict((physics.model,'unused',h,w,a['task_type'],b,frames,a['sp'],ff or peak))['ms'] for ff in (0,f)]
                    if f and min(costs)<150.:
                        continue
                    item = materialize(tasks,physics,world)
                    options.append(item)
                    candidates.append(item)
                allowed = [p for p in options if p['forecast']['T_ms'] <= min(base['forecast']['T_ms'],first['forecast']['T_ms'])
                           and p['forecast']['B_gpu_s'] <= base['forecast']['B_gpu_s']]
                best = min(allowed,key=lambda p:p['forecast']['E_j'],default=current)
                if best != current:
                    current,changed = best,True
            if not changed:
                break
    return candidates


def validation(data,design,native,physics,world):
    forbidden = set(design['baseline'])|set(design['cs'])
    errors = defaultdict(list)
    model = physics.model
    watts = {op:statistics.mean(1000*g.totals(v['steady'])['energy_j']/(g.totals(v['steady'])['ms']*k[7])
                               for k,v in data.items() if k in set(design['baseline']) and k[4] == op)
             for op in ('DIT','VAE')}
    for key,parts in data.items():
        if key in forbidden or key[0] != model or key[6] not in design['held_frames']:
            continue
        actual = g.totals(parts['steady'])
        cs = physics.predict(key)
        methods = [('ClockStrider_all_rungs',(cs['ms'],cs['energy_j']))]
        if key[-1] == r37.GRIDS[world][0]:
            t = native_predict(native,key)
            methods += [('Baseline_Boost',(t,t*key[7]*watts[key[4]]/1000)),
                        ('ClockStrider_Boost',(cs['ms'],cs['energy_j']))]
        for method,pred in methods:
            errors[method].append(tuple(100*abs(p/actual[k]-1) for p,k in zip(pred,('ms','energy_j'))))
    return {m:dict(n=len(v),time_pct=statistics.mean(t for t,_ in v),energy_pct=statistics.mean(e for _,e in v)) for m,v in errors.items()}


def build_cell(args):
    cell,stage,resolution,data = args
    world = stage['world_size']
    design = anchor_design(stage,resolution)
    missing = {arm:[list(k) for k in design[arm] if k not in data] for arm in ('baseline','cs')}
    info = dict(status='BLOCKED_MISSING_KNOTS' if any(missing.values()) else 'BUILDING',
                model=stage['stage'].split('__')[0],resolution=resolution,missing_knots=missing,
                anchors={k:[list(x) for x in design[k]] for k in ('baseline','cs')},
                held_frames=design['held_frames'])
    if any(missing.values()):
        return cell,dict(stage=stage,rows=[],**info),info
    # No fallback to dense calibration or old GA receipts.
    try:
        scheduler,_,_ = sparse.upstream()
        native,physics = fit_models({k:data[k] for k in design['baseline']},{k:data[k] for k in design['cs']},world)
        physics.model = info['model']
        prices = price_function(stage,native,physics)
        config = d.config_for(stage)
        g.check_native(config,prices)
        saved = Path.cwd()
        try:
            os.chdir(sparse.UPSTREAM)
            print(cell,'fresh equal-seed upstream search',flush=True)
            # Cache only repeated deterministic original fitness evaluations.
            # All chromosomes, random draws, seeds and objective values stay intact.
            with g.cache_fitness(scheduler):
                paired = g.planner.plan(stage,config,scheduler,prices)
        finally:
            os.chdir(saved)
        # Both fresh upstream placements are frozen before any oracle is built.
        rows = []
        for source,receipt in zip(config['plans'],paired['receipts']['plans'],strict=True):
            base = materialize(receipt['arms']['native']['tasks'],physics,world)
            first = materialize(receipt['arms']['cs']['tasks'],physics,world)
            chosen,guard = core.select(base,[base,first],joint_candidates(base,first,physics,world))
            chosen['Stage3_ClosedLoop']['closed_loop'] = core.hook_config('arachne',world)
            rows.append(dict(iter=source['iter'],warmup=source['phase']=='warmup',source=source,**chosen,guard=guard))
        # Oracle is *only* an evaluation path. Missing dense keys produce null
        # oracle metrics and block oracle reporting, not model-fitting fallback.
        fit = g.Fit(stage,{k:dict(parts=v,source=dict(kind='validated R61 pilot row',key=list(k)))
                           for k,v in data.items()}, {})
        idle = statistics.mean(physics.idle().values())
        missing_oracle = set()
        def oracle(op,sp,q,f,first):
            b,frames,h,w = q
            peak = r37.GRIDS[world][0]
            k = (physics.model,resolution,h,w,op,b,frames,sp,f or peak)
            value = fit.predict(k)
            if value['provenance'] == 'missing':
                missing_oracle.add(k)
                raise KeyError(k)
            seconds,joules = g.phase_cost(value,first)
            return seconds*1000,joules
        for row in rows:
            for arm in ARMS:
                try:
                    row[arm]['oracle'] = graph_score(row[arm]['tasks'],oracle,world,idle)
                except KeyError:
                    row[arm]['oracle'] = None
        all_oracle = all(row[a]['oracle'] is not None for row in rows for a in ARMS)
        info.update(status='READY_CPU',held_out_mape=validation(data,design,native,physics,world),
                    oracle_complete=all_oracle,missing_oracle_knots=[list(k) for k in sorted(missing_oracle)])
        if all_oracle:
            info['projection'] = core.summarize(rows)
        else:
            # Do not substitute predictions for missing oracle observations.
            projected = copy.deepcopy(rows)
            for row in projected:
                for a in ARMS:
                    row[a]['oracle'] = row[a]['forecast']
            info['forecast_only'] = core.summarize(projected)['forecast']
        return cell,dict(stage=stage,rows=rows,receipts=paired['receipts'],**info),info
    except (ValueError,KeyError,FileNotFoundError) as exc:
        info.update(status='BLOCKED_INPUT_OR_EXTRAPOLATION',reason=str(exc))
        return cell,dict(stage=stage,rows=[],**info),info


def build(paths,world=8,include_wan22=False,workers=1):
    data,inputs = load_profiles(paths,world)
    manifest = core.read(g.MANIFEST)
    hw = 'h100_8g' if world == 8 else 'rtx5090_16g'
    jobs, sources = [],[g.MANIFEST,*g.streams(paths)]
    for model in scope(include_wan22):
        for res in RESOLUTIONS:
            name = r45.STAGES[res][0]
            cell = f'{hw}__{model}__{name}'
            stage = g.trace(manifest,cell)
            sources.append(g.ROOT/manifest['cells'][cell]['trace'])
            jobs.append((cell,stage,res,{k:v for k,v in data.items() if k[0]==model and k[1]==res}))
    if workers == 1:
        results = list(map(build_cell,jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(build_cell,jobs))
    plan = dict(schema='arachne-3model-monotonic-r72-v1',world_size=world,arms=ARMS,models=scope(include_wan22),
                resolutions=RESOLUTIONS,include_wan22_appendix=include_wan22,stage3_hook=core.hook_config('arachne',world),
                baseline_contract=dict(frequency_aware=False,DVFS=False,knots=False,
                    predictor='unmodified upstream analytical+residual predictor, fresh typical Boost fit',
                    planner='unmodified scheduler.genetic_algorithm_schedule_v2, eight equal seeds',
                    fitness_cache='original deterministic evaluations only; identical search and objective values'),
                cells={cell:bundle for cell,bundle,_ in results})
    report = dict(gpu_executed=False,label='[C] CPU frozen-plan projection, un-audited',inputs=inputs,
                  cells={cell:info for cell,_,info in results},
                  assumptions=['R45 inclusive first/steady windows; no transition overhead projection',
                    'static Stage3 equals Stage2; online gain unobserved',
                    'oracle may use frame interpolation and measured sparse width/clock ratios; not an all-direct oracle',
                    'missing oracle keys never replaced by fitted forecasts'])
    ready_rows = [r for _,bundle,info in results if info.get('oracle_complete') for r in bundle['rows']]
    report['pooled_oracle'] = core.summarize(ready_rows) if ready_rows else None
    report['pooled_cells'] = [c for c,_,i in results if i.get('oracle_complete')]
    return plan,report,sources


def check_bundle(folder):
    plan,report = core.load_bundle(folder)
    core.require(plan['schema']=='arachne-3model-monotonic-r72-v1' and
                 plan['models']==list(scope(plan['include_wan22_appendix'])) and
                 plan['resolutions']==list(RESOLUTIONS) and tuple(plan['arms'])==ARMS, 'canonical matrix')
    core.require(len(plan['cells'])==len(plan['models'])*3,'matrix cardinality')
    core.require(plan['stage3_hook']==core.hook_config('arachne',plan['world_size']), 'Stage3 hook')
    core.require(plan['baseline_contract']['frequency_aware'] is plan['baseline_contract']['DVFS'] is
                 plan['baseline_contract']['knots'] is False, 'baseline enhancement')
    counts = defaultdict(int)
    for cell,bundle in plan['cells'].items():
        counts[bundle['status']] += 1
        design = anchor_design(bundle['stage'],bundle['resolution'])
        core.require(bundle['anchors']=={a:[list(k) for k in design[a]] for a in ('baseline','cs')}, 'anchor design drift')
        core.require(not set(bundle['held_frames']) & {k[6] for a in ('baseline','cs') for k in design[a]},'holdout leak')
        if bundle['status'] != 'READY_CPU':
            core.require(not bundle['rows'] and (any(bundle['missing_knots'].values()) or bundle.get('reason')), 'missing blocked reason')
            continue
        core.require(len(bundle['rows'])==60,'D46 IDs')
        d.validate_block(d.config_for(bundle['stage']),bundle['receipts'])
        for row in bundle['rows']:
            b,s,j,c = (row[a] for a in ARMS)
            core.require(core.weak(s['forecast'],b['forecast']), 'Stage1 regression')
            core.require(j==s if row['guard']['stage2_abstained'] else
                         core.strict(j['forecast'],b['forecast'],s['forecast']), 'Stage2 guard')
            core.require({k:v for k,v in c.items() if k!='closed_loop'}==j and
                         c['closed_loop']==plan['stage3_hook'],'Stage3 drift')
            for a in ARMS:
                r9.check_work(row['source'],d.config_for(bundle['stage'])['arms']['native'],row[a]['tasks'])
    return dict(check='PASS',gpu_executed=False,models=plan['models'],cells=len(plan['cells']),status=dict(counts))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--world-size',type=int,choices=(8,16),default=8)
    ap.add_argument('--profiles',type=Path,nargs='+')
    ap.add_argument('--include-wan22-appendix',action='store_true')
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--check',type=Path)
    ap.add_argument('--dry-run',action='store_true')
    args = ap.parse_args(argv)
    if args.check:
        print(json.dumps(check_bundle(args.check)))
        return
    core.require(args.out is not None and args.workers>0,'provide fresh --out and positive workers')
    plan,report,sources = build(args.profiles or [DEFAULT_PROFILES[args.world_size]],args.world_size,args.include_wan22_appendix,args.workers)
    sources += [Path(__file__),Path(sparse.__file__),Path(g.__file__),Path(core.__file__),Path(feedback.__file__),
                HERE.parent/'common/closed_loop_l2_r68.py']
    sources += [sparse.UPSTREAM/'t2v_flow'/part for part in ('planner/scheduler.py','planner/TopologyModel.py',
                'predictor/wan_dit_pre.py','predictor/wan_vae_pre.py')]
    # This upstream TopologyModel ignores params_file and uses built-in defaults;
    # the effective parameters are pinned by TopologyModel.py's source receipt.
    core.save_bundle(args.out,plan,report,sources)
    print(json.dumps(dict(bundle=str(args.out),cells={c:i['status'] for c,i in report['cells'].items()})))

if __name__ == '__main__':
    os.environ.setdefault('GA_NUM_CORES','1')
    main()
