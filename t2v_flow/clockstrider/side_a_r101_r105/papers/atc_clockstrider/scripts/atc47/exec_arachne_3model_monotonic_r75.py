#!/usr/bin/env python3
"""Rank-0 post-observation logging over private, byte-unchanged D46/R68 replay.

--check/--dry-run are CPU only. --execute is an explicit torchrun entrypoint.
--run is a separately authorized future site launch; no transport during check.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SCRIPTS=HERE.parent
sys.path[:0]=[str(HERE),str(SCRIPTS/'common')]
import arachne_d46 as d
from arachne_closed_loop_exec_r68 import Replay
import generate_hunyuan_aligned_arachne_d46_r37 as r37
from iter_progress_logger_r75 import IterProgressLogger

MODELS=('wan21_1_3b','cogvideox_5b','hunyuan_60l')
FINGERPRINT='11489c082f920c50798d11a36b346de778bf5841505d9b502250e0f0c31a35fb'
PREFIX='papers/atc_clockstrider/scripts/'


def check_fingerprint():
    actual=r37.fingerprint()
    d.require(actual==FINGERPRINT,'R37 fingerprint drift: '+actual)
    return actual


def load_plans(path,world,warmup=10,measured=50):
    check_fingerprint()
    bundle=d.read(path)
    model=bundle['stage']['stage'].split('__')[0]
    d.require(model in MODELS,'R75 main scope is the three canonical models only')
    return bundle,*d.preflight(bundle,world,warmup,measured)


def observed_metrics(sample):
    active=math.fsum(p['active_ms'] for r in sample['ranks'] for p in r['phases'])
    wall=sample['time_s']*1000
    return dict(T_iter_ms=wall,E_iter_j=sample['energy_j'],
                B_gpu_s=(len(sample['ranks'])*wall-active)/1000,
                cw_wait_ms=sample['switch_wait_ms'],targets_mhz=sample['requested_mhz'])


def _install_h100_daemon_reset():
    # Non-root non-privileged H100 cannot call nvmlDeviceResetGpuLockedClocks directly.
    # Route rank-local unlock (target == 0) through the root daemon's apply_delta RPC
    # so only this rank's GPU is unlocked without modifying pinned arachne_d46*.py.
    import h100_atc47_exec_ga_dags_v4 as v4
    def _daemon_call(self, target):
        if target == 0:
            self.client.rpc({'op': 'apply_delta', 'plan': {str(self.rank): 0}})
        else:
            self.client.set_clocks({self.rank: target})
    v4._ClockDevice.__call__ = _daemon_call


class LoggedReplay(Replay):
    def __init__(self,world,logger,*,rank,cell,closed_loop=False):
        super().__init__(world,closed_loop=closed_loop)
        if world==8:
            _install_h100_daemon_reset()
        self.logger,self.rank=logger,rank
        real_engine_replay=self.engine.replay
        def prewarming_engine_replay(w,config,pairs,args,nv,torch,dist,gloo,handle,writer,dev):
            # Pre-initialize every NCCL sub-group created by arachne_d46_worker.replay()
            # before iter=0 warmup begins so lazy communicator setup never adds 2-6s
            # first-arm spikes to whichever arm executes a rank-subset first.
            if getattr(dev,'type',None)!='cuda':
                return real_engine_replay(w,config,pairs,args,nv,torch,dist,gloo,handle,writer,dev)
            created=[]
            real_new_group=dist.new_group
            def tracked_new_group(ranks=None,*a,**kw):
                pg=real_new_group(ranks,*a,**kw) if ranks is not None else real_new_group(*a,**kw)
                backend=kw.get('backend')
                if backend in (None,'nccl') and pg is not None:
                    created.append((tuple(ranks) if ranks is not None else None,pg))
                return pg
            wrapped_schedule=self.api.schedule
            def prewarm_then_schedule(sched_pairs):
                non_member=getattr(dist.GroupMember,'NON_GROUP_MEMBER',object())
                warmed=0
                for ranks,pg in created:
                    if pg is not non_member:
                        ws=len(ranks) if ranks else dist.get_world_size(pg)
                        a_in=torch.zeros(ws,device=dev,dtype=torch.bfloat16)
                        a_out=torch.empty_like(a_in)
                        dist.all_to_all_single(a_out,a_in,group=pg)
                        if ws>1 and ranks:
                            li=ranks.index(rank)
                            sr=ranks[(li+1)%ws]
                            rr=ranks[(li-1)%ws]
                            s_t=torch.zeros(1,device=dev,dtype=torch.bfloat16)
                            r_t=torch.empty_like(s_t)
                            for req in dist.batch_isend_irecv([
                                dist.P2POp(dist.isend,s_t,sr,group=pg),
                                dist.P2POp(dist.irecv,r_t,rr,group=pg),
                            ]):
                                req.wait()
                        warmed+=1
                torch.cuda.synchronize()
                dist.barrier(group=gloo)
                if rank==0:
                    print(f'[R75 PREWARM] rank=0 initialized {warmed}/{len(created)} NCCL subgroups (a2a+ring) before iter=0',flush=True)
                yield from wrapped_schedule(sched_pairs)
            dist.new_group=tracked_new_group
            self.api.schedule=prewarm_then_schedule
            try:
                return real_engine_replay(w,config,pairs,args,nv,torch,dist,gloo,handle,writer,dev)
            finally:
                dist.new_group=real_new_group
                self.api.schedule=wrapped_schedule
        self.engine.replay=prewarming_engine_replay
        if rank!=0:
            return  # No logging wrappers at all on other ranks.
        original_schedule=self.api.schedule
        original_observation=self.api.observation
        context={}
        def schedule(pairs):
            for row,arm,tasks,dvfs in original_schedule(pairs):
                context.update(arm=arm,row=row)
                logger.set_context(cell=cell,arm=arm,iter=row['iter'])
                yield row,arm,tasks,dvfs
        def observation(row,ranks,world):
            try:
                sample=original_observation(row,ranks,world)
                # The immutable worker has finished its final barrier, NVML
                # energy read and all_gather_object before this hook is called.
                values=observed_metrics(sample)
                logger.record(cell=cell,arm=context['arm'],iter=row['iter'],**values)
                return sample
            except BaseException as error:
                logger.error_preserving_exception(error)
                raise
        self.api.schedule=schedule
        self.api.observation=observation


def _site():
    import launch_profiles_r53
    return launch_profiles_r53


def package(plans,world,closed_loop=False,warmup=10,measured=50,switch_ms=15.,save_on_cpu=False):
    bundle,config,pairs=load_plans(plans,world,warmup,measured)
    replay=Replay(world,closed_loop=closed_loop)
    proof=replay.dry_run(config,pairs)
    site=_site()
    names=('arachne_d46.py','arachne_d46_worker.py','arachne_d46_models.py',
        'h100_atc47_exec_ga_dags_v4.py','prepare_arachne_d46_equal_seed.py',
        'generate_hunyuan_aligned_arachne_d46_r37.py','profile_arachne_d46_r37.py',
        'arachne_closed_loop_exec_r68.py','arachne_closed_loop_l2_r68.py',Path(__file__).name)
    files={PREFIX+'atc47/'+n:(HERE/n).read_bytes() for n in names}
    for n in ('rtx5090_n16_atc48_exec_ga_dags.py','rtx5090_n16_atc48_step1_profile_costs.py'):
        files[PREFIX+'atc48/'+n]=(SCRIPTS/'atc48'/n).read_bytes()
    for n in ('iter_progress_logger_r75.py','closed_loop_l2_r68.py'):
        files[PREFIX+'common/'+n]=(SCRIPTS/'common'/n).read_bytes()
    files['node.sh']=site.NODE.read_bytes()
    raw=Path(plans).read_bytes()
    files['bundle.json']=raw
    digest=hashlib.sha256(raw).hexdigest()
    argv=[PREFIX+'atc47/'+Path(__file__).name,'--world-size',str(world),'--execute',
          '--plans','bundle.json','--out-dir','.','--sha256',digest,
          '--warmup-iters',str(warmup),'--meas-iters',str(measured),'--switch-ms',str(switch_ms)]
    if save_on_cpu:
        argv.append('--save-on-cpu')
    if closed_loop:
        argv.append('--closed-loop-l2')
    files['argv.json']=(json.dumps(argv)+'\n').encode()
    if world==8:
        files['worker.py']=site.WORKER
    files['SHA256SUMS']=''.join(f'{hashlib.sha256(v).hexdigest()}  {n}\n' for n,v in sorted(files.items())).encode()
    return files,argv,proof,digest


def stage(directory,files):
    directory=Path(directory).resolve()
    d.require(not any(part in ('r53_evidence','r57_evidence','r58_evidence','r61_evidence','r66_evidence',
        'r67_evidence','r69_evidence','r72_evidence') for part in directory.parts),'protected output directory')
    directory.mkdir(parents=True,exist_ok=False)
    for name,raw in files.items():
        target=directory/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(raw)


def pull_progress(folder,world):
    site=_site();gpu='h100' if world==8 else '5090'
    rows=[]
    for rank,host in enumerate(site.HOSTS[gpu]):
        try:
            result=subprocess.run(site.SCP+[f'{host}:{site.ROOT[gpu]}/out/{folder.name}/iter_progress.jsonl',
                str(folder/f'iter_progress_node{rank}.jsonl')],check=False,capture_output=True,text=True)
            rows.append(dict(host=host,returncode=result.returncode,stderr=result.stderr))
        except OSError as error:
            rows.append(dict(host=host,error=str(error)))
    (folder/'pullback_r75.json').write_text(json.dumps(rows,indent=2)+'\n')


def launch_and_collect(folder,files,argv,world):
    # The site launcher streams all node stdout/stderr to local host.log even on
    # failed NODE_RCS. Its early failure must not prevent the JSONL pullback.
    try:
        return _site().launch('h100' if world==8 else '5090',folder,files,argv,['result_r75.json'])
    finally:
        try:
            pull_progress(folder,world)
        except OSError as error:
            print('R75 progress pullback I/O failure: '+str(error),file=sys.stderr,flush=True)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--world-size',type=int,choices=(8,16),default=8)
    ap.add_argument('--plans',type=Path,required=True)
    ap.add_argument('--warmup-iters',type=int,default=10)
    ap.add_argument('--meas-iters',type=int,default=50)
    ap.add_argument('--switch-ms',type=float,default=15.)
    ap.add_argument('--closed-loop-l2',action='store_true')
    ap.add_argument('--save-on-cpu',action='store_true')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--out-dir',type=Path)
    ap.add_argument('--stage-dir',type=Path)
    ap.add_argument('--output-parent',type=Path,default=Path.cwd())
    ap.add_argument('--sha256')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--check','--dry-run',action='store_true')
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--run',action='store_true')
    args=ap.parse_args(argv)
    d.v4.admit_phase(0,args.switch_ms)
    bundle,config,pairs=load_plans(args.plans,args.world_size,args.warmup_iters,args.meas_iters)
    if args.execute:
        if args.sha256:
            d.require(hashlib.sha256(args.plans.read_bytes()).hexdigest()==args.sha256,'staged bundle digest mismatch')
        args.out=args.out or (args.out_dir/'result_r75.json' if args.out_dir else None)
        d.require(args.out is not None and not args.out.exists(),'provide fresh --out or --out-dir')
        rank=int(os.environ['RANK'])
        with IterProgressLogger(args.out.parent/'iter_progress.jsonl',rank=rank,suite='arachne',world_size=args.world_size,
            warmup_iters=args.warmup_iters,measured_iters=args.meas_iters) as logger:
            replay=LoggedReplay(args.world_size,logger,rank=rank,cell=config['stage'],closed_loop=args.closed_loop_l2)
            try:
                replay.execute(config,pairs,bundle,args)
            except BaseException as error:
                logger.error_preserving_exception(error)
                raise
        return 0
    files,worker_argv,proof,digest=package(args.plans,args.world_size,args.closed_loop_l2,args.warmup_iters,args.meas_iters,args.switch_ms,args.save_on_cpu)
    if args.stage_dir:
        stage(args.stage_dir,files)
    if not args.run:
        print(json.dumps(dict(proof,check='PASS',fingerprint=check_fingerprint(),transport_calls=0,
                              staged=bool(args.stage_dir),plans_sha256=digest)))
        return 0
    # Future explicitly authorized launch only; none of the CPU checks enter here.
    d.require(bundle.get('status','READY')=='READY','blocked or CPU-test-only bundle')
    folder=args.output_parent.resolve()/('r75-arachne-'+secrets.token_hex(8))
    stage(folder/'stage',files)
    try:
        launch_and_collect(folder,files,worker_argv,args.world_size)
    except (ValueError,OSError,subprocess.CalledProcessError) as error:
        print('R75 launch failed: '+str(error),file=sys.stderr,flush=True)
        return 1
    return 0

if __name__=='__main__':
    raise SystemExit(main())
