"""Deterministic aggregation. Use --official for early comparison, --check to verify files."""
from scripts.base import *
import io, csv, statistics as stat, collections
from decimal import Decimal
from proofs import sub

groups=json.loads(Path('configs/groups.json').read_bytes())
seeds=list(map(int,Path('upstream/code/notebooks_jason/max_of_4_seeds.txt').read_text().split()))
labels=['Brute','Cubic']+sub.names
assert labels==json.loads(Path('configs/strategies.json').read_bytes())
methods={k:[labels.index(x) for x in vs] for k,vs in groups.items()}
def read(file):
    with open(file,encoding='utf8',newline='') as f: return list(csv.DictReader(f))
def write(name,rows,check):
    tmp=io.StringIO()
    writer=csv.DictWriter(tmp,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    p=Path('results',name+'.csv')
    if check or p.exists(): assert p.read_text(encoding='utf8')==tmp.getvalue(),name
    else: p.write_text(tmp.getvalue(),encoding='utf8',newline='\n')
def batch(k,v,kind):
    if kind=='official': return [(f'{k}-{v}',s) for s in seeds]
    if kind=='R3': return [('train-4-64' if s==123 else 'replica-4-64',s) for s in seeds]
    return [('train-4-64',124),('train-4-64',125)]
def values(k,v):
    ref={}
    for f,label in [('brute-force','Brute'),('cubic','Cubic'),('subcubic',None)]:
        for row in read(f'data/{k}-{v}-{f}.csv'):
            name=label or row['tricks']
            key=int(float(row['seed'])),labels.index(name)
            assert key not in ref
            ref[key]=row
    return ref
def aggregate(kind,check):
    totals=[]; compare=[]; case_rows=[]; perf=[]; catalog=[]
    for k,v in (json.loads(Path('configs/plan.json').read_bytes())['configs'] if kind=='official' else [(4,64)]):
        ref=values(k,v)
        paper=[r for r in read('results/cache.csv') if int(r['k'])==k and int(r['v'])==v]
        denom=v**k
        local=[]; incl=[]; orig=[]
        for name,s in batch(k,v,kind):
            path=f'{name}-{s}.json'
            b=json.loads(Path('results/base',path).read_bytes())
            r=json.loads(Path('results/strategies',path).read_bytes())
            assert b['model']==r['model'] and b['model']['seed']==s
            stat0=b['baseline']
            local.append([stat0['accuracy'],b['cubic']]+[x/denom for x in r['checked_count']])
            incl.append(local[-1][:2]+[x/denom for x in r['inclusive_count']])
            p=r['performance']
            row=dict(k=k,v=v,seed=s,name=name,weight=b['model']['sha256'],kind=b['kind'],baseline=stat0['accuracy'],
              cubic=b['cubic'],baseline_s=b['baseline_s'],cubic_s=b['cubic_s'],cubic_check_s=b['check_s'],
              sub_all_s=p['wall_s'],sub_check_s=r['check_s'],base_bytes=b['bytes'],sub_bytes=r['bytes'],
              qk_ratio=b['mechanism']['ratio'],shift_changes=stat0.get('shift_changes',''),
              peak_bytes=max(b['peak_bytes'],r['peak_bytes']),quarantine=len(r['quarantined']),extra=r['extra_groups'])
            for j,(bound,actual) in enumerate(p['qk_err']):
                row[f'qk{j}_bound']=bound; row[f'qk{j}_actual']=actual
            for j,(bound,actual) in enumerate(p['eu_err']):
                row[f'eu{j}_bound']=bound; row[f'eu{j}_actual']=actual
            perf.append(row)
            if kind=='official':
                orig.append([])
                for i,x in enumerate(local[-1]):
                    data=ref[s,i]
                    y=float(data['accuracy' if i==0 else 'accuracy-bound'])
                    orig[-1].append(y)
                    same=not (i==0 and k!=4)
                    count_delta=''
                    if i==0 and k==4:
                        count_delta=stat0['correct']-int(data['num_correct'])
                    if i==1:
                        val=data['correct-count-lower-bound']
                        if 'e' not in val.lower(): count_delta=b['check']['accepted']-int(Decimal(val))
                    compare.append(dict(k=k,v=v,seed=s,strategy=i,metric=b['kind'] if i==0 else 'bound',
                      cache=y,local=x,delta_pp=100*(x-y),count_delta=count_delta,
                      status=('different_estimators' if not same else 'integer_diff' if count_delta not in ['',0]
                              else 'outside' if abs(x-y)>1e-7 else 'within'),
                      inclusive=incl[-1][i],cache_error=data.get('err-upper-bound',''),
                      local_error=p['qk_err'][(i-2)//10][0] if i>1 else ''))
            result=dict(k=k,v=v,seed=s,weight=b['model']['sha256'])
            for group,idx in methods.items():
                result[group]=max(local[-1][i] for i in idx)
                result[group+'_id']=max(idx,key=local[-1].__getitem__)
            case_rows.append(result)
        for (group,idx),pr in zip(methods.items(),paper,strict=True):
            assert group==pr['method']
            series=[max(line[i] for i in idx) for line in local]
            fixed=[max(line[i] for i in idx) for line in incl]
            cache=[max(line[i] for i in idx) for line in orig]
            if cache: assert abs(stat.mean(cache)-float(pr['mean']))<1e-14
            m=stat.mean(series); y=float(pr['r0_mean']); sd=float(pr['r0_std'])
            totals.append(dict(k=k,v=v,method=group,n=len(series),paper=y,paper_sd=sd,cache=float(pr['mean']),
                mean=m,pop_sd=stat.pstdev(series),sample_sd=stat.stdev(series),minimum=min(series),maximum=max(series),
                delta_pp=100*(m-y),inclusive=stat.mean(fixed),
                outside_2sd=sum(abs(x-y)>2*sd for x in series),
                cache_diff_gt_1e7=sum(abs(x-z)>1e-7 for x,z in zip(series,cache)) if cache and (k==4 or group!='Brute') else ''))
        for i,label in enumerate(labels):
            seq=[line[i] for line in local]
            catalog.append(dict(k=k,v=v,id=i,tricks=label,
                 qk=sub.QK[(i-2)//10] if i>1 else '',eu=sub.EU[((i-2)%10)//2] if i>1 else '',
                 attn=sub.ATTN[i%2] if i>1 else '',table_groups='|'.join(g for g,ids in methods.items() if i in ids),
                 mean=stat.mean(seq),sd=stat.pstdev(seq),
                 cache=stat.mean(x[i] for x in orig) if orig else '',
                 author_flops=stat.mean(float(ref[s,i]['proof-flop-estimate']) for s in seeds) if i>1 else ''))
    for key,data in [('summary',totals),('models',case_rows),('cost',perf),('catalog',catalog),('paired',compare)]:
        if data: write(kind+'-'+key,data,check)
    print(kind,len(case_rows),len(catalog),len(compare))
    if compare: print(collections.Counter((r['k'],r['v'],r['status']) for r in compare))
    for r in totals:
        if r['k']==4 or r['method'] in ['Brute','Cubic','SubCubic']: print(r['k'],r['v'],r['method'],round(r['mean'],9),round(r['pop_sd'],7),round(r['inclusive'],7))
if __name__=='__main__':
    for kind in (['official'] if '--official' in sys.argv else ['official','R3','controls']):
        aggregate(kind,'--check' in sys.argv)
