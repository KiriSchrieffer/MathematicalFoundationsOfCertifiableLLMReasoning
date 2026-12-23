"""Convert a trusted source to a narrow bit-preserving FC2 weight file.

Only an input adapter. The independent checker reads the resulting little-
endian bits directly, and never needs an NPZ decoder or a saved table.
"""
import argparse,io,json,sys,struct,zipfile
from pathlib import Path
if __name__=="__main__" and not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from rankcheck.rules import MAGIC,MATRICES,RAW_LIMIT
    from rankcheck.io import need,capped,Weights,digest
else:
    from .rankcheck.rules import MAGIC,MATRICES,RAW_LIMIT
    from .rankcheck.io import need,capped,Weights,digest


def load_npz(source):
    import numpy as np
    cells={}
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        files=z.infolist()
        need(len(files)==7 and {t.filename for t in files}=={a+".npy" for a in MATRICES},"member names")
        need(sum(t.file_size for t in files)<=RAW_LIMIT,"expanded weight length")
        for file in files:
            need(0<file.file_size<=RAW_LIMIT and file.compress_type in
                 (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED),"weight entry")
            with z.open(file) as f:raw=f.read(RAW_LIMIT+1)
            need(len(raw)==file.file_size,"short weight member")
            src=io.BytesIO(raw)
            version=np.lib.format.read_magic(src)
            need(version in ((1,0),(2,0)),"npy version")
            reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
            dims,fortran,dtype=reader(src,max_header_size=2048)
            need(len(dims)==2 and all(type(t) is int and 1<=t<=128 for t in dims) and
                 dtype.str=="<f4" and not fortran,"little-endian row-major binary32 expected")
            body=src.read()
            need(len(body)==4*dims[0]*dims[1],"weight byte length")
            cells[file.filename[0]]=dims,body
    v,d=cells["E"][0]
    k=cells["P"][0][0]
    for t,(dims,_) in cells.items():
        need(dims==({"P":k,"E":v}.get(t,d),v if t=="U" else d),"matrix shape")
    return (k,v,d),b"".join(cells[t][1] for t in MATRICES)


def convert(source,flat=None,pin=None):
    if pin is not None:need(digest(source)==pin,"source archive digest")
    if flat is None:
        shape,body=load_npz(source)
    else:
        shape,body=tuple(flat),source
    need(len(shape)==3 and all(type(s) is int and 1<=s<=128 for s in shape),"dimensions")
    raw=struct.pack("<8sHHHH",MAGIC,*shape,7)+body
    Weights(raw,template=shape[0]==3 and shape[1]>12)
    return raw


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("original")
    cli.add_argument("output",type=Path)
    cli.add_argument("--source-sha")
    cli.add_argument("--flat",nargs=3,type=int,metavar=("K","V","D"))
    args=cli.parse_args()
    with capped(args.original,RAW_LIMIT) as f:source=f.read(RAW_LIMIT+1)
    need(len(source)<=RAW_LIMIT,"weight adapter cap")
    out=convert(source,args.flat,args.source_sha)
    with args.output.open("xb") as f:f.write(out)
    print(json.dumps({"source":digest(source),"raw":digest(out),"length":len(out)}))


if __name__=="__main__":main()
