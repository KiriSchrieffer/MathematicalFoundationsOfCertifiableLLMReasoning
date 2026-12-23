"""Extend the three prespecified controls to the remaining 150 paper seeds."""
from scripts.base import *
from scripts.train import train_one,put,torch,sha
from scripts.strategies import case

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds=list(map(int,Path('upstream/code/notebooks_jason/max_of_4_seeds.txt').read_text().split()))
    original=json.loads(Path('models/train-4-64.json').read_bytes())
    assert original['source_sha256']==digest('scripts/train.py')
    assert original['training']['seed_function_sha256']==digest('scripts/extract.py')
    records={}
    path=Path('models/replica-4-64.json')
    cfg={k:v for k,v in original.items() if k!='models'}
    cfg['training']['seeds']=[s for s in seeds if s!=123]
    cfg['replica_sha256']=digest(__file__)
    if path.exists():
        saved=json.loads(path.read_bytes())
        records=saved.pop('models')
        assert cfg==saved
    for seed in cfg['training']['seeds']:
        if str(seed) not in records:
            info,weights,log=train_one(seed)
            file=Path(f'models/replica-4-64-{seed}.npz')
            trace=Path(f'logs/replica-4-64-{seed}.csv')
            for dst,blob in [(file,weights),(trace,log)]:
                if dst.exists(): assert digest(dst)==sha(blob)
                else: put(dst,blob)
            info.update(file=file.as_posix(),sha256=sha(weights),log=trace.as_posix(),log_sha256=sha(log))
            records[str(seed)]=info
            commit(path,dict(cfg,models=records))
        entry=records[str(seed)]
        assert digest(entry['log'])==entry['log_sha256']
        print('R3',seed,entry['sha256'],entry['wall_s'],flush=True)
    for seed in cfg['training']['seeds']:
        base('replica-4-64',seed)
        case('replica-4-64',seed)
if __name__=='__main__': main()
