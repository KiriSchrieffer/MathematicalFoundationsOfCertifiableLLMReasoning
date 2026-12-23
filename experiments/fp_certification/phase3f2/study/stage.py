"""Extract only the seven original little-endian matrices from pinned model files."""
from ...phase3f1.base import E,source
from ..issuer.emit import put,pack,digest
from pathlib import Path
import io,json
import numpy as np

HERE=Path(__file__).resolve().parents[1]


def stage():
    rows=[]
    for i,(k,v,n) in enumerate(((4,64,96),(5,64,32),(10,64,32),(20,64,32),(10,128,16))):
        for j in range(1,n+1):
            seed=61000+1000*i+j
            path=E/f"results/confirm_v1/training/{k}-{v}/{seed}/model.npz"
            a=source(path)
            with np.load(io.BytesIO(a),allow_pickle=False) as f:
                W={c:f[c] for c in f.files}
            raw=pack(W)
            rows.append(dict(seed=seed,shape=[k,v,32],original=digest(a),raw=digest(raw),bytes=len(raw)))
            put(HERE/f"corpus/{seed}/model.f32",raw)
    put(HERE/"study/models.json",json.dumps(rows,sort_keys=True,indent=1).encode()+b"\n")
    print(len(rows),sum(t["bytes"] for t in rows))


if __name__=="__main__":stage()
