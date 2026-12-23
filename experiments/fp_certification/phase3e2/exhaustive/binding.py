"""Post-seal loading of exactly the ten historical K=5 strict F0 ID sets.

This module never participates in proving, ranking, or determining a split.
The caller must have sealed its entire prediction before loading these IDs.
"""
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path

import numpy as np

from ...phase3c.checker import GRAPH, require, validate


HERE=Path(__file__).resolve().parent/"results"
PRIMARY="fb66d6839269984c89a59cc6b505eb82a21e2a64c6ec1e5661fb2002ee6bf49e"
SECOND_PLAN="486b3320d1f2320c803f8d2db13a154ba92dd987e6d758856ac2ad5c288e4b7c"
SECOND_BUILD="6c16a1c3add55887720c5e7ef6f0220ea7502a62765f1aa8e32bed6cc488501f"
SECOND_COMPLETE="d7e8c8a69e297d2d8cf1c63ea9e1de006d067f7a113893149024068f8c9f6b0d"
DOMAIN=64**5


def _read(p, sig):
    b=p.read_bytes()
    require(sha256(b).hexdigest()==sig,"F0 digest mismatch for "+p.name)
    return b


def _array(path, meta, count):
    require(meta["shape"]==[count] and meta["dtype"]=="<u4" and
            type(count) is int and 0<=count<=DOMAIN,"F0 shape")
    zipped=_read(path,meta["sha256"])
    require(len(zipped)==meta["bytes"],"F0 compressed size")
    with gzip.GzipFile(fileobj=BytesIO(zipped)) as stream:
        data=stream.read(4*count+4097)
    require(len(data)<=4*count+4096,"F0 trailing data")
    b=BytesIO(data)
    ids=np.load(b,allow_pickle=False)
    require(b.read(1)==b"" and ids.dtype.str=="<u4" and ids.shape==(count,) and
            sha256(ids).hexdigest()==meta["raw"],"F0 member archive")
    if count:
        require(int(ids[-1])<DOMAIN and np.all(ids[1:]>ids[:-1]),"F0 membership order")
    ids.flags.writeable=False
    return ids


def verified_ids(w,seed,*,repeat=True):
    """Sorted C-order uint32 non-strict IDs. Default requires both completed scans.

    repeat=False explicitly accepts only the complete pinned primary pass.
    No values are returned for a mismatched seed, shape, graph, or weight set.
    """
    require(type(seed) is int and type(repeat) is bool,"ID API type")
    require(validate(w)==(5,64,32),"F0 oracle is scoped to K=5, V=64, d=32")
    digest=sha256(json.dumps(w,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()
    folder=HERE/"v1"
    complete=json.loads(_read(folder/"complete.json",PRIMARY))
    plan=json.loads(_read(folder/"plan.json",complete["plan"]))
    records=[r for r in complete["results"] if r["cohort"]=="five" and r["seed"]==seed]
    require(len(records)==1 and ["five",seed] in plan["jobs"],"seed not in sealed ten")
    parent=folder/"five"/str(seed)
    row=json.loads(_read(parent/"checked.json",records[0]["checked"]))
    require(row["seed"]==seed and row["shape"]==[5,64,32] and row["weight"]==digest and
            row["domain"]==DOMAIN and row["graph"]==GRAPH and
            row["strict"]+row["failed"]==DOMAIN and
            row["target_ties"]+row["strict_wrong"]==row["failed"],"F0 scope")
    ids=_array(parent/"failed.npy.gz",row["failed_archive"],row["failed"])
    if not repeat:
        return ids
    folder=HERE/"reference_v1"
    plan=json.loads(_read(folder/"plan.json",SECOND_PLAN))
    build=json.loads(_read(folder/"build.json",SECOND_BUILD))
    require(not build["fma"] and plan["graph"]==GRAPH and plan["primary"]==PRIMARY,"second kernel")
    completion=json.loads(_read(folder/"complete.json",SECOND_COMPLETE))
    require(completion["plan"]==SECOND_PLAN and completion["build"]==SECOND_BUILD and
            len(completion["results"])==10,"second sweep incomplete")
    agreements=[r for r in completion["results"] if r["seed"]==seed]
    require(len(agreements)==1 and agreements[0]["primary"]==records[0]["checked"],"second archive scope")
    evidence=agreements[0]
    parent=folder/str(seed)
    require(evidence==json.loads((parent/"agreement.json").read_bytes()),"second archive status")
    second=json.loads(_read(parent/"sealed.json",evidence["sealed"]))
    require(second["domain"]==DOMAIN and second["weights"]==digest and second["seed"]==seed and
            second["strict"]==row["strict"] and second["target_ties"]==row["target_ties"] and
            second["archive"]["raw"]==row["failed_archive"]["raw"] and evidence["exact_ids"],
            "independent oracle disagrees")
    require(np.array_equal(ids,_array(parent/"failed.npy.gz",second["archive"],row["failed"])),
            "ID disagreement")
    return ids
