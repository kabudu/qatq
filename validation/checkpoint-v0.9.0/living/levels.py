from pathlib import Path
import subprocess
import numpy as np
# Synthetic-free tuning only on session 0. Do not select on evaluation sessions.
for ty in ("f16","bf16"):
    a=np.fromfile(Path("target/data")/(ty+"0"),dtype="<u2").reshape(4,512,1024)
    for i,x in enumerate(a):
        candidates=[x,x.T,x.reshape(512,8,128).transpose(2,0,1),x.reshape(512,8,128).transpose(1,0,2)]
        def size(x,k):
            buf=np.ascontiguousarray(x).view(np.uint8).reshape(-1,2).T.tobytes()
            return len(subprocess.check_output(["zstd","-q",f"-{k}","-c"],input=buf))
        print(ty,i,[[size(y,l) for l in (1,3,6)] for y in candidates])
