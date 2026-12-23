"""Cross-check local release logs, numerical summaries and frozen fingerprints."""
from scripts.base import *
from scripts.summary import aggregate,read
import re, subprocess
from PIL import Image
if not __debug__: raise ValueError('assertions must be enabled')
def records():
    result={}
    for kind in ('official','R3','controls'):
        aggregate(kind,True)
        review=json.loads(Path('results/review',kind+'.json').read_bytes())
        assert all(digest(p)==v for p,v in review['sources'].items())
        for row in review['records']:
            key=row['case']
            assert key not in result
            b=Path('results/base',key+'.json')
            s=Path('results/strategies',key+'.json')
            assert digest(b)==row['base'] and digest(s)==row['sub']
            base=json.loads(b.read_bytes())
            strategies=json.loads(s.read_bytes())
            assert digest(b.with_suffix('.npz'))==base['cert_sha256']
            assert digest(s.with_suffix('.npz'))==strategies['cert_sha256']
            assert base['model']==strategies['model'] and digest(base['model']['file'])==base['model']['sha256']
            assert all(digest(p)==h for r in (base,strategies) for p,h in r['sources'].items())
            result[key]=(base,strategies)
    assert len(result)==908
    return result

def logs(data):
    seen=[set(),set()]
    for name in ['pilot','base','base-train','centered-pilot','strategies','replicas']:
        for line in Path('logs',name+'.log').read_text(encoding='utf8').splitlines():
            if '.json ' not in line: continue
            key,rest=line.split('.json ')
            b,s=data[key]
            if '[' in rest:
                acc,bound,other=rest.split(' ',2)
                parts=other.split('] ')
                assert float(acc)==b['baseline']['accuracy'] and float(bound)==b['cubic']
                assert json.loads(parts[0]+']')==[round(b[k],4) for k in ('baseline_s','cubic_s','check_s')]
                assert int(parts[1])==b['peak_bytes']
                slot=0
            else:
                best,extra,failed,t,c,_,peak,size=rest.split()
                assert float(best)==max(s['checked_count'])/b['check']['total']
                assert int(extra)==s['extra_groups'] and int(failed)==len(s['quarantined'])==0
                assert float(t)==s['performance']['wall_s'] and float(c)==s['check_s']
                assert int(peak)==s['peak_bytes'] and int(size)==s['bytes']
                slot=1
            assert key not in seen[slot]
            seen[slot].add(key)
    assert set(data)==seen[0]==seen[1], (len(seen[0]),len(seen[1]))
    assert 'Ran 19 tests' in Path('logs/tests.log').read_text() and Path('logs/tests.log').read_text().strip().endswith('OK')
    for name in ('replica-4-64','train-4-64'):
        cfg=json.loads(Path('models',name+'.json').read_bytes())
        assert cfg['source_sha256']==digest('scripts/train.py')
        assert cfg['training']['seed_function_sha256']==digest('scripts/extract.py')
        if 'replica_sha256' in cfg: assert digest('scripts/replicas.py')==cfg['replica_sha256']
        for r in cfg['models'].values(): assert digest(r['log'])==r['log_sha256']
    other=json.loads(Path('results/second-enumeration.json').read_bytes())
    assert other['correct']==data['4-64-123'][0]['baseline']['correct']
    seq=np.load('results/base/4-64-123.npz')['failed']
    assert other['failed_ids_sha256']==hashlib.sha256(seq.tobytes()).hexdigest()
    assert all(digest(p)==h for p,h in json.loads(Path('results/deviation.json').read_bytes())['sources'].items())
    assert len(json.loads(Path('results/boundary.json').read_bytes()))==2

def check_tables():
    # Compare numbers as printed in the formal report to regenerated source rows.
    report=Path('reports/REPORT.md').read_text(encoding='utf8')
    rows=[line.strip('|').split('|') for line in report.splitlines() if line.startswith('|')]
    local=read('results/official-summary.csv')
    train=read('results/R3-summary.csv')
    table=[r for r in rows if len(r)==4 and '±' in r[2] and r[1][0].isdigit()]
    names=['Brute','Cubic','SubCubic','NoMean','LowQK','SvdQK','LowEU','LowBoth','QuadQK','QuadBoth','SvdEU','SvdBoth']
    assert len(table)==12
    def matches(text,raw):
        from decimal import Decimal
        d=Decimal(text.strip())
        assert abs(d-Decimal(raw)*100)<=Decimal('0.50001')*(Decimal(10)**d.as_tuple().exponent),(text,raw)
    for name,row in zip(names,table):
        for val,source,sd in [(row[2],local,'pop_sd'),(row[3],train,'sample_sd')]:
            r=next(x for x in source if x['method']==name)
            matches(row[1],r['paper'])
            mean,std=val.split('±')
            matches(mean,r['mean'])
            matches(std,r[sd])
    ext=[r for r in rows if len(r)==6 and ' / ' in r[0] and r[0][0].isdigit()]
    assert len(ext)==4
    for row in ext:
        k,v=row[0].split(' / ')
        for val,method,key in zip(row[1:],['Cubic','Cubic','SubCubic','Brute','Brute'],['paper','mean','mean','mean','cache']):
            matches(val,next(r[key] for r in local if r['k']==k and r['v']==v and r['method']==method))
    print('Checked printed Max-of-4 and extension tables')

def docs():
    check_tables()
    images=list(Path('figures').glob('*.png'))
    assert len(images)==5
    for p in images:
        with Image.open(p) as im:
            assert im.width>=1400 and im.height>=600
            im.verify()
    for p in [*Path('.').glob('*.md'),*Path('reports').glob('*.md'),Path('environment/README.md'),Path('verification/brute.md')]:
        for ref in re.findall(r'\]\(([^)\n]+)\)',p.read_text(encoding='utf8')):
            if not ref.startswith(('https://','http://','#')):
                assert (p.parent/ref.split('#')[0]).exists(), (p,ref)

def seal():
    files={}
    for top in ['configs','scripts','proofs','verification','environment','tests','reports','figures','results','models','logs','upstream','data']:
        for p in sorted(Path(top).glob('*')):
            if p.is_file() and p.suffix in ('.py','.cpp','.md','.png','.txt','.json','.csv','.npz','.db','.log') and p.name not in ('audit.log','paper.txt'):
                files[p.as_posix()]=digest(p)
    for p in ('AGENTS.md','README.md','PROTOCOL.md'): files[p]=digest(p)
    out=Path('SHA256.json')
    if '--check' in sys.argv or out.exists():
        assert json.loads(out.read_bytes())==files
    else: commit(out,files)
    print('Top-level files sealed',len(files),'nested cases covered via review digests')
if __name__=='__main__':
    subprocess.run([sys.executable,'-m','scripts.cache','--check'],check=True)
    data=records()
    logs(data)
    if '--preflight' not in sys.argv:
        seal()
        docs()
    print('OK',len(data),'models',len(data)*101,'certificates and',len(data),'evaluations')
