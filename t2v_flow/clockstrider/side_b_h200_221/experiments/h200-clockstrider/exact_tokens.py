"""Partition logical Wan patch tokens without inserting any model positions."""
def partition(total,width):
    assert isinstance(total,int) and total>=width>=1
    base,extra=divmod(total,width)
    lengths=[base+int(i<extra) for i in range(width)]
    assert sum(lengths)==total and max(lengths)-min(lengths)<=1
    return lengths

def grid(shape,width):
    b,f,h,w=shape
    assert b>0 and f%4==1 and h%16==w%16==0
    tokens=((f+3)//4)*(h//16)*(w//16)
    sizes=partition(tokens,width)
    return dict(bfhw=list(shape),width=width,per_clip=tokens,global_tokens=b*tokens,
                per_rank=[b*x for x in sizes],wire_only_padding=b*(width*max(sizes)-tokens))

def full(shapes,widths):
    assert len(shapes)==len(widths)
    records=[grid(shape,width) for shape,width in zip(shapes,widths)]
    dense=sum(grid(shape,1)['global_tokens'] for shape in shapes)
    assert dense==sum(sum(v['per_rank']) for v in records)
    return dict(jobs=records,tokens=dense,additional_model_tokens=0)

# Confirmed against the selected rows in the three original *_129 logs.
MIXED={360:[4,109,352,656],720:[4,29,1280,720],1080:[4,9,1072,1936]}
DIRECT=(('CS_Time_GA_Unl','CS_Time_GA_Persist'),('CS_EDP_GA_Unl','CS_EDP_GA_Knee'),
        ('CS_EDP_GA_Unl','CS_EDP_GA_SlackDVFS'))

def mixed(fit,names):
    rows={}
    for name in names:
        fit_rows=fit[name]['trace']
        sizes={}
        for k,kind,p,_,_,_,ds,g in fit_rows:
            assert kind in ('DIT','VAE') and len(set(g))==p and ds.startswith('h')
            key=int(ds[1:])
            assert key in MIXED and (kind,key) not in sizes
            sizes[kind,key]=p
        assert len(sizes)==6
        rows[name]=full(list(MIXED.values()),[sizes['DIT',key] for key in MIXED])
    assert len({v['tokens'] for v in rows.values()})==1
    return rows

def record(shape,ranks,index,actual):
    dims=grid(shape,len(ranks))
    assert actual==dict(clips=shape[0],per_clip=dims['per_clip'],width=len(ranks),
        local=dims['per_rank'][index],team=dims['per_rank'],total=dims['global_tokens'])
    return dict(bfhw=list(shape),local=actual['local'],width=actual['width'],index=index)

def observed(events,tasks):
    # Verify one real shard per assigned participant, including rank order.
    assert tasks
    expected=[{} for row in events]
    for name,(shape,ranks) in tasks.items():
        assert len(ranks)==len(set(ranks)) and len(ranks)>0
        dims=grid(shape,len(ranks))
        for ix,r in enumerate(sorted(ranks)):
            expected[r][name]=dict(bfhw=list(shape),local=dims['per_rank'][ix],width=len(ranks),index=ix)
    for event,truth in zip(events,expected,strict=True):assert event['tokens']==truth
    total=sum(v['local'] for event in events for v in event['tokens'].values())
    assert total==sum(grid(shape,1)['global_tokens'] for shape,ranks in tasks.values())
    return total

def mixed_actual(events,trace,task_name):
    tasks={task_name(t):(MIXED[int(t[6][1:])],t[-1]) for t in trace if t[1]=='DIT'}
    assert len(tasks)==3
    return observed(events,tasks)
