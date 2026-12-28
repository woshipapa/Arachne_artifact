"""Bind both original Git trees and the one-file extensions to the experiment."""
from pathlib import Path
import subprocess,hashlib,itertools
from hydra_inputs import HETU
from genetic_sources import REV

ARACHNE_CS='ded4bbc803596530f0fe2a61decf18229e42ea79'
HETU_CS='0e549b6c2ca62e5aacc61d3e62ee36bf1da76b21'
HETU42='100b90b22c905f9411d484fa0d90f536390b5874'
HA42='ed76f28b11e24b9198c3362e80afd945035c15fef63d28b9212926a896b9557a'
A='t2v_flow/'
H='examples/hydraulis/strategy/'
AA=A+'clockstrider_freq_adapter.py'
HA=H+'clockstrider_freq_planner.py'
ADAPTERS={AA:'d9a04293fae1954448d3702dd9bae442b5b70acc0a058e9be916480dec52b748',
          HA:'fbe8394bbd4acf4789ba1b5ed047dccdabcc8617fb2b22bdbaed638c0429c380'}

def sha(blob):return hashlib.sha256(blob).hexdigest()
def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args])

def source(root,video,d42=False):
    assert not (video and d42)
    if video:
        base,code,adapter=REV,ARACHNE_CS,AA
        files=[A+name+'.py' for name in ('executor/DynamicForwardStepHandler','planner/planner','planner/TopologyModel',
                            'planner/scheduler','predictor/wan_dit_pre','predictor/wan_vae_pre')]
    else:
        base,code,adapter=HETU,HETU42 if d42 else HETU_CS,HA
        files=[H+name+'.py' for name in ('cost_model','new_dynamic','new_planning')]
    root=Path(root)
    assert git(root,'rev-parse','HEAD').decode().strip()==code
    assert git(root,'rev-parse','HEAD~' if video else 'HEAD~4' if d42 else 'HEAD~3').decode().strip()==base
    assert git(root,'diff','--name-only',base,code).decode().splitlines()==[adapter]
    assert not git(root,'status','--porcelain','--untracked-files=no')
    records={}
    for file in files+[adapter]:
        original=git(root,'show',(code if file==adapter else base)+':'+file)
        assert original==(root/file).read_bytes()
        records[file]=sha(original)
    assert records[adapter]==(HA42 if d42 else ADAPTERS[adapter])
    return dict(base=base,codesign=code,delta=[adapter],sha256=records)

def topology(path):
    rows=Path(path).read_bytes()
    data=[s.split() for s in rows.decode().splitlines() if s.startswith('GPU')][:8]
    assert [v[0] for v in data]==[f'GPU{i}' for i in range(8)]
    matrix=[v[1:9] for v in data]
    assert all(cell==('X' if i==j else 'NV18') for i,row in enumerate(matrix) for j,cell in enumerate(row))
    numa=[int(v[-2]) for v in data]
    assert numa==[0,0,0,0,1,1,1,1]
    return dict(sha256=sha(rows),world=8,machine_size=8,gpu_links=matrix,numa=numa,
                scope='single node, measured NV18 on each off-diagonal pair, no cross-host term')

def check_topology(path):
    from t2v_flow.planner.TopologyModel import TopologyModel
    doc=topology(path)
    model=TopologyModel('fit_results.json',machine_size=doc['machine_size'],enable_topology=True)
    assert [model.nic_to_numa[model._gpu_to_group_label(i)] for i in range(8)]==doc['numa']
    keys=[s for n in (1,2,4,8) for s in itertools.combinations(range(8),n)]
    assert all(model.score_bitmask(s)==(1.,0.) and model.predict_penalty(s)==1 for s in keys)
    return dict(**doc,local_teams=len(keys),local_penalty=1.,numa_cost=0.)
