"""Optional bootstrap for source tree and extra diagnostic blobs. Run in the experiment directory."""
from pathlib import Path
from scripts.fetch import download
from urllib.request import urlopen
import json,hashlib
def bootstrap():
    path=Path('upstream/code.zip')
    repo='https://codeload.github.com/JasonGross/guarantees-based-mechanistic-interpretability/zip/'
    sha=json.loads(Path('configs/plan.json').read_bytes())['commit']
    if not path.exists():
        data=urlopen(repo+sha,timeout=160).read()
        path.write_bytes(data)
    for row in json.loads(Path('upstream/max_of_4.py.json').read_bytes())['tree']:
        p=row['path']
        s=p.split('_')[0]
        if s in ('11130','15662') and p.endswith('/run_batch_loss_accuracy-True'):
            download(('max_of_4.py',p,s+'-fail.db'))
        if s=='123' and '.db/' not in p and p.endswith(('/find_min_gaps','/shared_proof_search','/subcubic_verify_proof')):
            download(('max_of_4.py',p,'main123-'+p.split('/')[-1]+'.db'))
if __name__=='__main__': bootstrap()
