"""Compare supplemental schedule records to the exact upstream task DAGs."""
import json,hashlib,sys,subprocess
from pathlib import Path
import yaml

REV='7f79aa5b8cb3c7f4b1e5476765f2956681807ebb'
BUNDLE='bbd436b1c6902ae5dea2b807c868b765ff3ad1b8'
ROOT=Path('t2v_flow/planner/generated_schedules')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def inspect(path,world):
    raw=path.read_bytes()
    tasks=yaml.safe_load(raw)['tasks']
    assert len(set(t['name'] for t in tasks))==len(tasks)
    byname={t['name']:t for t in tasks}
    mismatch=[]
    cross=[]
    batches={}
    for task in tasks:
        key=task['name']
        group=task['gpus']
        arg=task['args']
        assert set(task['dependencies'])<=set(byname)
        assert 0<=min(group)<=max(group)<world and len(set(group))==len(group)
        b,f,h,w,slot,kind,*_=key.split('_')
        shape=list(map(int,[b,f,h,w]))
        assert arg['task_type']==kind and slot.startswith('rank')
        assert min(shape)>0 and shape[1]%4==1
        if kind=='DIT':
            parent=arg['data_source_task']
            assert parent in task['dependencies'] and byname[parent]['args']['task_type']=='VAE'
            assert parent.split('_')[:5]==key.split('_')[:5]
        else:
            assert kind=='VAE' and slot not in batches
            batches[slot]=shape
        if len(group)!=arg['sp']:mismatch.append(dict(name=key,declared=arg['sp'],assigned=len(group)))
        if min(group)//8!=max(group)//8:cross.append(key)
    assert len(batches)*2==len(tasks)
    assert {t['args']['data_source_task'] for t in tasks if t['args']['task_type']=='DIT'}=={
        t['name'] for t in tasks if t['args']['task_type']=='VAE'}
    return tasks,dict(sha256=sha(raw),batches=batches,assigned=[len(t['gpus']) for t in tasks],
        declared=[t['args']['sp'] for t in tasks],mismatches=mismatch,cross_host_tasks=cross)

def check(artifact,bundle):
    ref=bundle.read_bytes()
    assert sha(ref)=='63a35ab68ce20ba561fda3644a4a63924e6da343c13189db3cd51bff18b3d71f'
    docs=json.loads(ref)
    output=dict(artifact=REV,reference=BUNDLE,bundle_sha256=sha(ref),groups={})
    revision=subprocess.check_output(['git','-C',str(artifact),'rev-parse','HEAD'],text=True).strip()
    assert revision==REV
    for section,n in [('h100_8g',8),('n16',16)]:
        for label,items in docs[section].items():
            cases=[]
            assert len(items)==20
            for row in items:
                path=ROOT/row['source_yaml']
                assert path.is_relative_to(ROOT) and '..' not in path.parts
                tasks,info=inspect(artifact/path,n)
                assert tasks==row['tasks']
                assert info['sha256']==sha(subprocess.check_output(['git','-C',str(artifact),'show',REV+':'+str(path)]))
                assert sorted(t[:2] for t in info['batches'].values())==sorted(row['clips'])
                assert all(t[2:]==row['res'] for t in info['batches'].values())
                cases.append(dict(path=row['source_yaml'],**info))
            output['groups'][label]=dict(verified=len(cases),world=n,
                num_sp_mismatch=sum(bool(x['mismatches']) for x in cases),
                num_bad_tasks=sum(len(x['mismatches']) for x in cases),
                num_cross_host=sum(bool(x['cross_host_tasks']) for x in cases),
                cases=cases)
    assert sum(v['verified'] for v in output['groups'].values())==120
    return output

if __name__=='__main__':print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
