"""Feasibility only. Proxy candidates exclude metadata, verification and I/O."""
import numpy as np
import subprocess as sp
from pathlib import Path
import tempfile, time
exe = Path("target/v080").resolve()
for ty in ("f16","bf16"):
    file = Path("target/data/"+ty+"0").resolve()
    layout = file.with_name(ty)
    x = np.fromfile(file,dtype="<u2").reshape(4,512,1024)
    with tempfile.TemporaryDirectory() as cwd:
        def cli(*args):
            return sp.check_output([exe,"checkpoint","portable",*args],cwd=cwd,text=True).strip()
        pin = cli("pack",layout,file,"base")
        start = time.perf_counter()
        cli("restore","base",pin,"copy")
        t = time.perf_counter()-start
        assert Path(cwd,"copy").read_bytes()==x.tobytes()
        print(ty,"v080 PB01",Path(cwd,"base").stat().st_size+32,"cli_ms",round(t*1000,3))
    def enc(a):
        raw=a.tobytes()
        b=sp.check_output(["zstd","-1","-q","-c"],input=raw)
        assert sp.check_output(["zstd","-d","-q","-c"],input=b)==raw
        return len(b)
    def split(a):
        return np.array([a>>8,a&255],dtype="u1")
    scores=[]
    for i,a in enumerate(x):
        row=[enc(a),enc(split(a))]
        for k in [1,128,1024]:
            b=a.flatten()
            b[k:]^=b[:-k].copy()
            assert np.array_equal(np.bitwise_xor.accumulate(b.reshape(-1,k),axis=0).ravel(),a.ravel())
            row.append(enc(split(b)))
        row.append(enc(split(a^x[i^1])))
        scores.append(row)
    print("rawZ split channel head128 token layer",np.sum(scores,axis=0),"oracle_no_layer",np.min(np.array(scores)[:,:5],axis=1).sum())
    y=np.fromfile(str(layout)+"2",dtype="<u2").reshape(x.shape)
    print("identical prefix rows",np.all(x[:,:384]==y[:,:384]),"append8_fraction",8/512,"branch16_ideal_savings",15/16*384/512,"first_layer_fraction",.5,"retile_input_bytes",x[:,:32].nbytes)
    print("split+estimated framing",[(n,sum(enc(split(a[j:j+n]))+200 for a in x for j in range(0,512,n))+512) for n in [32,128,512]])
