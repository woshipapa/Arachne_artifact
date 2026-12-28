#!/usr/bin/env python3
"""R37 offline workload, exact-key audit and conditional R16 planning. No CUDA imports."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT.parents[1]
DATA = PROJECT / 'data'
OUTPUT = DATA / 'arachne_d46_hunyuan_aligned_r37'
R31 = DATA / 'arachne_d46_plans_r31/h100_8g'
CURVES = DATA / 'h100_8gpu_curves_atc11'
EXCHANGE = ROOT.parent / 'exp-exchange'
SIDE = 'origin/side\x2db/h200-221'
VIDEOS = 'results/h200-clockstrider/d46/videos.json'
BLOB = 'd8ad8ae2a564875e3d5e4e8b67c4465e4a0c8cb1'
HY = 'hunyuan_60l'
COG = 'cogvideox_5b'
W14 = 'wan21_14b'
W13 = 'wan21_1_3b'
W22 = 'wan22_5b'
# Intra-node R16 candidates. No ATC46 or inter-node timing is pooled.
WIDTHS = {HY: [2, 4, 6, 8], COG: [1, 2, 3, 5, 6], W14: [2, 4, 5, 8],
          W13: [1, 2, 3, 4, 6], W22: [1, 2, 3, 4, 6]}
STAGES = ('Stage1_360p', 'Stage2_720p', 'Stage3_1080p_F57')
EXT = 'Stage3_1080p_F129_ext'
DOMAINS = ('360p_129', '720p_129', '1080p_57', '1080p_129')
GRIDS = {8: (1980, 1650, 1500, 1350), 16: (0, 2100, 1800, 1650)}
DEVICES = {8: 'h100_8g', 16: 'rtx5090_16g'}
SWEEPS = {8: CURVES / 'h100_atc47_f4_predictor_sweep.json',
          16: DATA / 'rtx5090_16gpu_atc48/5090_n16_atc48_f4_predictor_sweep.json'}
KEY = ('model', 'resolution', 'h', 'w', 'op', 'b', 'f', 'sp', 'mhz')
MODE = dict(precision='bf16', recompute='non_reentrant_per_block', vae_pass='eval_no_grad',
            save_on_cpu=False, depth='full', gradient_policy='R16')
BUDGET = {8: {'DIT': 12, 'VAE': .35}, 16: {'DIT': 30, 'VAE': .55}}
SCRIPT = 'papers/atc_clockstrider/scripts/atc47/'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    return sha(path.read_bytes())


def ref_path(path):
    return os.path.relpath(path, ROOT)


def counts(rows):
    tally = Counter(tuple(pair) for r in rows for pair in r['clips'])
    return [[b, f, n] for (b, f), n in sorted(tally.items())]


def summary(rows):
    pairs = counts(rows)
    return dict(iters=len(rows), clips=sum(t[-1] for t in pairs), bf_count=pairs,
                frames=sorted({t[1] for t in pairs}), batches=sorted({t[0] for t in pairs}))


def parse_log(text, count=60):
    pattern = r'\[Iter (\d+) \| Rank (\d+)\] Shapes: .*?Size\(\[(\d+), (\d+), 3, (\d+), (\d+)\]'
    rows = defaultdict(list)
    for match in re.finditer(pattern, text):
        i, rank, b, f, h, w = map(int, match.groups())
        rows[i].append((rank, b, f, h, w))
    logical, dp4, ranks = [], [], []
    for i in sorted(rows):
        if len(logical) == count:
            break
        ordered = sorted(rows[i])
        # The F57 log mixes 1968x1056 and 1072x1936 in source 35. R16 has
        # one resolution per iteration. Skip the whole row instead of relabeling a clip.
        if i == 35 and {r[-2:] for r in ordered} == {(1968, 1056), (1072, 1936)}:
            continue
        require([r[0] for r in ordered] == list(range(8)), 'expected eight ordered source ranks')
        starts = [j for j in range(8) if not j or ordered[j][1:] != ordered[j-1][1:]][:4]
        # R16 keeps the first four runs. Restore only actual duplicate ranks within them.
        chosen = sorted(starts + [j for j in range(8) if j not in starts][:4-len(starts)])
        h, w = ordered[0][-2:]
        require(all(ordered[j][-2:] == (h, w) for j in chosen), 'mixed shape inside one DP4 row')
        def row(indices):
            return dict(iter=i, h=h, w=w, clips=[list(ordered[j][1:3]) for j in indices])
        logical.append(row(starts))
        dp4.append(row(chosen))
        ranks.append(chosen)
    require(len(logical) == count, 'incomplete input')
    return logical, dp4, ranks


def references(sources):
    def load(path):
        raw = path.read_bytes()
        sources[ref_path(path)] = sha(raw)
        return json.loads(raw)

    def git(*args):
        return subprocess.check_output(['git', '-C', EXCHANGE, *args])

    require(git('rev-parse', f'{SIDE}:{VIDEOS}').decode().strip() == BLOB, 'remote branch source changed')
    raw = git('cat-file', 'blob', BLOB)
    sources[f'{SIDE}:{VIDEOS}@{BLOB}'] = sha(raw)
    videos = json.loads(raw)
    side = {}
    for key in DOMAINS:
        rows = videos['extensions'][key]
        cases = videos['cohorts'].get(key, {}).get('cases', [])
        side[key] = dict(extensions=rows, raw_bf_count=sorted_counts(c[:2] for r in rows for c in r),
                         cohort_bf_count=sorted_counts(c[:2] for r in cases for c in r['shapes']))
    iters = {}
    for name, domain in zip(STAGES, DOMAINS):
        path = ROOT.parent / 'anonymous_Arachne_artifact/simulation_data' / f'simulation_log_hunyuan_{domain}.txt'
        raw = path.read_bytes()
        sources[ref_path(path)] = sha(raw)
        logical, dp4, ranks = parse_log(raw.decode())
        cell = HY + '__' + name
        if name in STAGES[:2]:
            stored = load(R31 / (cell + '.plans.json'))['stage']
            require(stored['stage'] == cell and stored['iters'] == logical, 'R31 drift')
        else:
            old = load(CURVES / 'atc47_ga_yamls/ga_replan_summary_8g.json')['stages'][cell]['iters']
            require(len(old) == 6 and all({k: r[k] for k in logical[0]} == logical[i]
                                          for i, r in enumerate(old)), 'F57 prefix drift')
        require(summary(logical)['frames'] == summary(dp4)['frames'], 'DP4 changed frame support')
        iters[name] = dict(r16=logical, dp4=dp4, ranks=ranks, exact_r16=summary(logical),
                           dp4_summary=summary(dp4), source=ref_path(path))
    ext_file = DATA / 'h100_16gpu_n16_atc46/ga_yamls_v2/ga_replan_summary_v2.json'
    ext = load(ext_file)['stages'][HY + '__' + EXT]
    require(ext['synthetic_frame_extension'] and len(ext['iters']) == 6, 'unexpected extension')
    rows = [{k: row[k] for k in ('iter', 'h', 'w', 'clips')} for row in ext['iters']]
    require(summary(rows)['frames'] == [57, 65, 81, 93, 105, 117, 129], 'extension drift')
    side['1080p_129']['long_pairs'] = [p for p in side['1080p_129']['raw_bf_count'] if p[1] >= 57]
    return dict(stages=iters, side_b=side, extension=dict(rows=rows, source=ref_path(ext_file),
                synthetic=True, summary=summary(rows)))


def sorted_counts(pairs):
    return [[b, f, n] for (b, f), n in sorted(Counter(map(tuple, pairs)).items())]


def quarantined(world, model, sp):
    return world == 8 and sp == 8 and model in (COG, W22)


def grid(world, op):
    return GRIDS[world] if op == 'DIT' else (GRIDS[world][0], 1650)


def mode(world):
    return dict(MODE, vae_model='DefaultWan22VAEEncoder' if world == 16 else 'atc47_v4._VAE')


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def raw_problem(row, op):
    if row.get('oom') is True:
        return 'oom'
    if row.get('oom') is not False:
        return 'missing_oom_status'
    if op == 'DIT':
        if row.get('flop_ratio') != 1 or row.get('l_single') != ((row['f']+3)//4)*(row['w']//16)*(row['h']//16):
            return 'work_mismatch'
        if not positive(row.get('energy_j_scaled')):
            return 'invalid_energy'
    if op == 'VAE' and not positive(row.get('energy_j')):
        return 'invalid_energy'
    if not positive(row.get('ms_scaled' if op == 'DIT' else 'ms')):
        return 'invalid_time'
    return None


class Inventory:
    """Only the named ATC47/48 sweeps can contribute legacy evidence. Never glob for prices."""
    def __init__(self, world, sources):
        self.world = world
        self.rows = {}
        self.oom = set()
        self.prices = {}
        self.stats = {}
        self.excluded = Counter()
        self.sources = sources
        data = SWEEPS[world].read_bytes()
        sources[ref_path(SWEEPS[world])] = sha(data)
        sweep = json.loads(data)
        require(tuple(sweep['freq_rungs']) == GRIDS[world], 'wrong device sweep')
        self.sweep = sweep
        for model, entry in sweep['models'].items():
            for res, stage in entry['stages'].items():
                for op in ('DIT', 'VAE'):
                    rec = Counter()
                    for r in stage[op.lower()+'_rows']:
                        if quarantined(world, model, r['sp']):
                            self.excluded[op] += 1
                            continue
                        shape = (model, res, r['b'], r['f'], r['sp'])
                        key = (*shape, op, r.get('freq'))
                        problem = raw_problem(r, op)
                        if problem == 'oom':
                            self.oom.add(shape)
                        rec[problem or 'observed'] += 1
                        if key in self.rows:
                            raise ValueError(f'duplicate sweep key {key}')
                        self.rows[key] = r
                    self.stats[f'{model}/{res}/{op}'] = dict(rec)

    def inspect(self, key):
        model, res, h, w, op, b, f, sp, freq = key
        require(not quarantined(self.world, model, sp), 'T35')
        if key in self.prices:
            return 'calibrated'
        if (model, res, b, f, sp) in self.oom:
            return 'oom'
        r = self.rows.get((model, res, b, f, sp, op, freq))
        if r is None:
            return 'absent'
        issue = raw_problem(r, op)
        if issue:
            return issue
        if (r['h'], r['w']) != (h, w):
            return 'different_hw'
        # F4 does not record a per-key full-builder memory or replay-mode attestation.
        return 'scaled_probe' if op == 'DIT' else 'vae_unverified'


def all_keys(stage):
    world = stage['world_size']
    model, name = stage['stage'].split('__')
    res = name.split('_')[1]
    shapes = sorted({(r['h'], r['w'], b, f) for r in stage['iters'] for b, f in r['clips']})
    for h, w, b, f in shapes:
        for sp, op in itertools.product(stage['sps'], ('DIT', 'VAE')):
            for freq in grid(world, op):
                yield model, res, h, w, op, b, f, sp, freq


def align(inventory, reference, model, name):
    """Keep the exact reference separately. Never infer a larger feasible batch from fewer frames."""
    widths = WIDTHS[model]
    original = dict(stage=model+'__'+name, world_size=inventory.world, sps=widths, iters=reference)
    # A conservative probe target. Only retain a multi-batch comparator with a successful
    # exact DiT probe at every width. Even B1 needs a full-depth peak guard before use.
    def batch(row, b, f):
        if model == HY or b == 1:
            return b
        res = name.split('_')[1]
        for candidate in range(b, 1, -1):
            if all(inventory.inspect((model, res, row['h'], row['w'], 'DIT', candidate, f, s, mhz))
                   in ('calibrated', 'scaled_probe') for s in widths for mhz in GRIDS[inventory.world]):
                return candidate
        return 1
    rows = [dict(r, clips=[[batch(r, b, f), f] for b, f in r['clips']]) for r in reference]
    return dict(original, iters=rows), original


def validate_price(row, world, key):
    require(row['world'] == world and row['mode'] == mode(world), 'mode mismatch')
    require(row.get('hardware') == DEVICES[world] and row.get('source') == 'R37.full_depth', 'wrong device or source')
    require(positive(row['capacity']) and positive(row['window_ms']), 'nonfinite measurement')
    require(key[7] in WIDTHS[key[0]] and key[8] in grid(world, key[4]), 'invalid rung or SP')
    require(tuple(row[k] for k in KEY) == key and not quarantined(world, key[0], key[7]), 'wrong key')
    require(row['oom'] is False and row['flop_ratio'] == 1 and positive(row['ms']), 'failed timing')
    require(positive(row['energy_j']) and row['window_ms'] >= 500, 'invalid energy window')
    require(0 < row['peak_reserved'] <= row['max_used'] <= row['capacity'] * .95, 'unsafe peak')
    require(row['ranks'] == list(range(key[7])) and row['samples'] >= 1, 'missing SP ranks')
    require(row['clock_ack'] is True, 'unacknowledged clock')


def import_profiles(inventory, directory, allowed, fingerprint):
    if directory is None:
        return
    for path in sorted(directory.glob(f'{DEVICES[inventory.world]}__*.jsonl')):
        inventory.sources[ref_path(path)] = sha(path.read_bytes())
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row[k] for k in KEY)
                require(row['contract_sha256'] == fingerprint and key in allowed, 'unrequested profile')
                validate_price(row, inventory.world, key)
                require(key not in inventory.prices, 'duplicate profile')
                inventory.prices[key] = row


def audit(stage, inventory):
    states = {key: inventory.inspect(key) for key in all_keys(stage)}
    return states, dict(sorted(Counter(states.values()).items()))


def exact_prices(legacy, world, table, widths, native, layers):
    """Retain Native predictors and R16 knee selection. CS has no curve fit or fallback."""
    dit, vae = native
    def price(row):
        inputs = {arm: [] for arm in ('native', 'cs')}
        clocks = {}
        for i, ((b, f), ident) in enumerate(zip(row['clips'], d.r9.dataset_ids(row), strict=True)):
            genes = {arm: dict(task_id=i, dataset_id=ident, dit=[], vae=[]) for arm in inputs}
            options = {}
            for sp in widths:
                def get(op, mhz):
                    return table[row['h'], row['w'], op, b, f, sp, mhz]
                knee = legacy._select_knee_freq(sorted(GRIDS[world]), lambda mhz: get('DIT', mhz)['ms']/1000,
                                                lambda mhz: get('DIT', mhz)['energy_j'])
                options[sp] = knee, get('VAE', 1650 if world == 8 else 0)['ms']/1000
            floor = min(k[2] for k, _ in options.values())
            for sp, ((mhz, seconds, joules), vt) in options.items():
                clocks[i, 'DIT', sp] = d.target(world, int(mhz))
                clocks[i, 'VAE', sp] = 1650 if world == 8 else 0
                h, w = row['h'], row['w']
                genes['native']['vae'].append([sp, float(vae.predict(bs=b, f=f, h=h, w=w, sp=sp))])
                genes['native']['dit'].append([sp, float(dit.predict(bs=b, frame=f, h=h, w=w, sp=sp, layers=layers))])
                cost = legacy.frequency_aware_effective_cost(seconds, joules, floor, legacy.ALPHA_ENERGY)
                genes['cs']['dit'].append([sp, float(cost)])
                genes['cs']['vae'].append([sp, vt])
            for arm, gene in genes.items():
                inputs[arm].append(gene)
        return inputs, clocks
    return price


def run_ga(stage, inventory):
    import plan_arachne_d46 as planner
    world = inventory.world
    model, name = stage['stage'].split('__')
    table = {}
    for key in all_keys(stage):
        row = inventory.prices[key]
        validate_price(row, world, key)
        table[key[2:]] = row
    config = d.config_for(stage)
    saved = Path.cwd()
    try:
        if world == 8:
            import atc47_step2_ga_replan_8g as legacy
            entry = next(e for e in legacy.STAGE_LOGS if e[:2] == (model, name))
            predictor, res, layers = entry[2:5]
        else:
            import atc48_step2_fit_predictor_and_ga_dags as legacy
            predictor, res, layers = legacy.PRED_MAP[model, name]
            legacy._patch_topo(legacy._fit_topo(inventory.sweep))
        native = legacy._load_upstream_predictors(predictor, res)
        prices = exact_prices(legacy, world, table, stage['sps'], native, layers)
        bundle = planner.plan(stage, config, legacy.scheduler, prices)
        cfg, pairs = d.preflight(bundle, world)
        proof = d.dry_run(cfg, pairs)
        require(proof['FLOP_r'] == '1.0000' and len(pairs) == 60, 'D46 preflight failed')
        return bundle, proof
    finally:
        os.chdir(saved)


sys.path[:0] = [str(HERE), str(HERE.parent/'atc48')]
import arachne_d46 as d


def fingerprint():
    files = [HERE/'arachne_d46_models.py', HERE/'arachne_d46_worker.py', HERE/'arachne_d46.py',
             HERE/'h100_atc47_exec_ga_dags_v4.py', HERE.parent/'atc48/rtx5090_n16_atc48_exec_ga_dags.py',
             HERE/'profile_arachne_d46_r37.py']
    return d.r9.digest({ref_path(p): sha(p.read_bytes()) for p in files})


def supported(world, model):
    return world != 16 or model != W13


def commands(world, cell):
    args = ('--standalone --nnodes=1 --nproc-per-node=8' if world == 8 else
            '--nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}" '
            '--master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:?}"')
    wrapper = ('atc47/h100_atc47_exec_ga_dags_v4_d46.py' if world == 8 else
               'atc48/rtx5090_n16_atc48_exec_ga_dags_d46.py')
    plans = f'"$R37/plans/{cell}.plans.json"'
    return dict(profile=f'torchrun {args} {SCRIPT}profile_arachne_d46_r37.py --execute --manifest "$R37/missing_cal_keys.json" '
                        f'--cell {cell} --out-dir "${{PROFILE_OUT:?}}"',
                dry_run=f'python -IB {SCRIPT}../{wrapper} --plans {plans} --dry-run',
                execute=f'torchrun {args} {SCRIPT}../{wrapper} --execute --plans {plans} --warmup-iters 10 '
                        f'--meas-iters 50 --out "${{RESULTS:?}}/{cell}.json"')


def missing_rows(states):
    groups = defaultdict(dict)
    for key, status in states.items():
        if status != 'calibrated':
            groups[key[:-1]][key[-1]] = status
    return [dict(zip(KEY[:-1], shape), missing_mhz=sorted(gaps), reason_by_mhz=gaps)
            for shape, gaps in groups.items()]


def estimate(world, missing):
    # Explicit planning allowances only. Never returned to the scheduler.
    seconds = sum(len(g['missing_mhz']) * (1.5 + 2 * BUDGET[world][g['op']]) for g in missing)
    return round((60 + 1.1 * seconds) / 60, 2) if missing else 0


def secondary_evidence(sources):
    """Summarize other receipts separately. No model, clock or platform borrowing."""
    evidence = {}
    paths = [CURVES/'h100_atc20_step1_cost_table.json',
             DATA/'rtx5090_16gpu_curves_atc11/5090_atc20_step1_cost_table_n16.json',
             CURVES/'h100_atc47_val_full60l_8g.json', CURVES/'h100_atc47_real_ga_dags_8g.json',
             CURVES/'h100_atc47_real_ga_dag_8g_cog2.json',
             DATA/'rtx5090_16gpu_atc48/5090_n16_atc48_real_ga_dag_stage1.json',
             DATA/'rtx5090_16gpu_curves_atc11/5090_n16_atc48_f4_predictor_sweep.json']
    for path in paths:
        data = path.read_bytes()
        sources[ref_path(path)] = sha(data)
        doc = json.loads(data)
        rec = dict(suite=doc['suite'])
        if 'step1_cost_table' in path.name:
            rec.update(models=sorted({v['model'] for v in doc['stages'].values()}),
                       reason='legacy stage task table, no R16 operation-mode and peak record')
        elif 'val_full' in path.name:
            rec.update(clips={m:{s:t['clips'] for s,t in a['stages'].items()} for m,a in doc['models'].items()},
                       reason='isolated full-layer anchors, no R16 mode or peak receipt')
        elif 'f4_predictor' in path.name:
            rec.update(reason='earlier partial ATC48 copy, no duplicate admission', models=sorted(doc['models']))
            later = json.loads(SWEEPS[16].read_text())
            rec['identical_overlapping_stages'] = all(
                r == later['models'][m]['stages'][res] for m,a in doc['models'].items() for res,r in a['stages'].items())
        else:
            rec.update(cells=sorted(doc.get('cells',doc.get('stages',{}))),
                       reason='whole replay has no exact per-op MHz and peak receipt')
            for k in ('gradient_offload','save_on_cpu_activations','cpu_grad_post_accumulate_hooks'):
                if k in doc:
                    rec[k] = doc[k]
        evidence[ref_path(path)] = rec
    return evidence


def generate(out, profiles=None):
    out = out.resolve()
    require(not out.exists(), 'output already exists; use a fresh destination')
    require(not out.is_relative_to(R31.parent.resolve()), 'R31 is read-only')
    require(profiles is None or profiles.is_dir(), 'missing profile directory')
    sources = {ref_path(p): sha(p.read_bytes()) for p in [Path(__file__), HERE/'plan_arachne_d46.py',
               HERE/'prepare_arachne_d46_equal_seed.py', HERE/'h100_atc47_f4_predictor_sweep.py',
               HERE.parent/'atc48/rtx5090_n16_atc48_f4_predictor_sweep.py']}
    refs = references(sources)
    signature = fingerprint()
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    def emit(name, value):
        files[name] = dump(out/name, value)
    emit('hunyuan_reference.json', refs)
    emit('auxiliary_inventory.json', secondary_evidence(sources))
    report = dict(schema='arachne-r37-v1', tier='exploratory', gpu_executed=False,
                  sources=sources, contract_sha256=signature, seeds=list(d.r9.SEEDS),
                  warmup_ids=list(range(10)), measured_ids=list(range(10, 60)),
                  arms=list(d.ARMS), devices={}, cells={}, files=files,
                  FLOP_r_required='1.0000', reference='hunyuan_reference.json',
                  missing='missing_cal_keys.json', extension='F129_ext_audit.json')
    gap = dict(schema='r37-exact-keys-v1', contract_sha256=signature, cells={},
               estimate=dict(seconds_per_call=BUDGET, warmup=1, min_window_ms=500,
                             clock_and_dispatch_seconds=1.5, overhead=1.10, startup_minutes=1,
                             method='one warmup plus max(500ms,one call) rounded to calls; planning allowances only'))
    unmatched, extension, blocked, oom_records = {}, {}, {}, {}
    for world, platform in DEVICES.items():
        inv = Inventory(world, sources)
        report['devices'][platform] = dict(world=world, mode=mode(world), dit_mhz=grid(world,'DIT'),
            vae_mhz=grid(world,'VAE'), sweep=ref_path(SWEEPS[world]), raw=inv.stats,
            excluded_sp8=dict(inv.excluded), peak_reserved_field_in_sweep=False)
        oom_records[platform] = [dict(zip(('model','resolution','b','f','sp','op','mhz'), key))
                                 for key, row in inv.rows.items() if row['oom']]
        stages = {}
        for model, name in itertools.product(WIDTHS, STAGES):
            # Freeze the input before incorporating any new evidence.
            stages[model, name] = align(inv, refs['stages'][name]['dp4'], model, name)
        allowed = {key for stage, _ in stages.values() for key in all_keys(stage)}
        import_profiles(inv, profiles, allowed, signature)
        for (model, name), (stage, original) in stages.items():
            cell = platform + '__' + stage['stage']
            trace = 'aligned_traces/'+cell+'.json'
            emit(trace, stage)
            states, hist = audit(stage, inv)
            missing = missing_rows(states)
            supported_cell = supported(world, model)
            count = sum(len(g['missing_mhz']) for g in missing)
            minutes = estimate(world, missing)
            entry = dict(trace=trace, world=world, model=model, stage=name, sps=stage['sps'],
                         references=dict(exact='hunyuan_reference.json', original_batches='unmatched_hunyuan_bf.json'),
                         arm_sps={a:stage['sps'] for a in d.ARMS},
                         memory_verified=not missing, estimated_gpu_min_basis='allocation size x wall minutes',
                         input=summary(stage['iters']), required=len(states), statuses=hist,
                         missing=count, calibrated=len(states)-count, plan=None,
                         r16_supported=supported_cell, commands=commands(world, cell),
                         estimated_wall_min=minutes, estimated_gpu_min=round(minutes*world, 2))
            report['cells'][cell] = entry
            if supported_cell:
                config = d.config_for(stage)
                require(config['arms']['native'] == config['arms']['cs'], 'asymmetric R16 contract')
                entry['config_sha256'] = d.r9.digest(config)
            else:
                entry['blocker'] = 'R9 contract rejects world=16 wan21_1_3b and ATC48 has no native mapping'
                entry['commands'] = {'profile': entry['commands']['profile']}
            if missing:
                entry['status'] = 'needs-profile' if supported_cell else 'needs-executor-and-profile'
                gap['cells'][cell] = dict(keys=missing, **{k:entry[k] for k in
                    ('world','required','missing','estimated_wall_min','estimated_gpu_min','commands','status')})
            elif supported_cell:
                bundle, proof = run_ga(stage, inv)
                entry.update(status='planned', plan='plans/'+cell+'.plans.json', dry_run=proof)
                emit(entry['plan'], bundle)
            else:
                entry['status'] = 'needs-executor'
            # Audit the original B,F grid even where the comparator uses a smaller B.
            original_states = states if original == stage else audit(original, inv)[0]
            original_gaps = missing_rows(original_states)
            table = []
            for i,(r,t) in enumerate(zip(original['iters'],stage['iters'],strict=True)):
                for j,((b,f),(new_b,new_f)) in enumerate(zip(r['clips'],t['clips'],strict=True)):
                    require(f == new_f, 'changed frame count')
                    if b != new_b:
                        table.append([i,j,b,f,new_b])
            unmatched[cell] = dict(changes=table, hunyuan_bf_count=counts(original['iters']),
                                   missing_at_reference_b=original_gaps)
            entry['changed_batches'] = len(table)
            entry['unmatched_reference_keys'] = sum(len(g['missing_mhz']) for g in original_gaps)
            if any(v == 'oom' for v in states.values()):
                blocked[cell] = missing_rows({k:v for k,v in states.items() if v == 'oom'})
        for model in WIDTHS:
            stage = dict(stage=model+'__'+EXT, world_size=world, sps=WIDTHS[model], iters=refs['extension']['rows'])
            states, hist = audit(stage, inv)
            extension[platform+'__'+stage['stage']] = dict(status='needs-profile' if set(hist)-{'calibrated'} else 'calibrated',
                statuses=hist, keys=missing_rows(states), required=len(states))
    emit('F129_ext_audit.json', extension)
    emit('unmatched_hunyuan_bf.json', dict(change_columns=['iter','slot','hunyuan_b','f','aligned_b'],cells=unmatched))
    emit('memory.json',dict(observed_oom=oom_records, blocked_keys=blocked, peak_guard=.95,
             policy='Unknown peak blocks admission. Keep reference intact. Multi-batch comparators require an exact clean DiT anchor at every width and rung. B1 is a probe target only.'))
    emit('missing_cal_keys.json', gap)
    # Keep the exact support and distinct ID rules visible without requiring the upstream checkout.
    report['reference_rules'] = dict(
        r16='R31 exact first 60 for 360p and 720p. F57 uses the upstream log with the ATC47 six-row prefix.',
        dp4='First four adjacent runs. Restore repeated ranks in source order only where R16 has fewer than four tasks.',
        excluded_f57_source_iter=35, reason='mixed 1968x1056 and 1072x1936; one H,W per R16 row',
        side_b='raw extension and cohort counts independent of R31; no concatenation',
        f129='16xH100 v2 synthetic 6-row coverage only. No timing transfer.')
    report['calibration'] = dict(shape_key=list(KEY), common_sps=WIDTHS,
        source='ATC47/48 raw diagnostics and exact R37 replay receipts only',
        matcher='Ordered H,W; all DiT and VAE rungs at every width; no fitting, imputation or silent SP pruning',
        quarantine='T35: exclude all atc46b_v3 and the H100 ATC47 CogVideoX/Wan22 SP8 add-on; native HY and Wan14 SP8 retained',
        time_arms='Upstream trained Native predictors. Exact full-depth prices for CS. Same R16 topology and GA.',
        memory='Per-rank micro-profile before admission. Whole-plan VRAM and clocks still require hardware preflight.')
    cells = list(report['cells'].values())
    report['summary'] = dict(cells=len(cells), plans=sum(bool(c['plan']) for c in cells),
        iters=sum(c['input']['iters'] for c in cells), required=sum(c['required'] for c in cells),
        missing=sum(c['missing'] for c in cells), r16_supported=sum(c['r16_supported'] for c in cells),
        by_device={p:dict(cells=len(part),missing=sum(c['missing'] for c in part),
                         profile_keys=sum(c['missing'] for c in part),
                         gpu_min=round(sum(c['estimated_gpu_min'] for c in part),2),
                         replay_supported_gpu_min=round(sum(c['estimated_gpu_min'] for c in part if c['r16_supported']),2))
                   for p in DEVICES.values() for part in [[v for k,v in report['cells'].items() if k.startswith(p)]]})
    dump(out/'manifest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--profile-dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(generate(args.out, args.profile_dir)['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
