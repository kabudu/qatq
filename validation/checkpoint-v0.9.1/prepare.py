import hashlib,json,subprocess as sp,os
from pathlib import Path
def q(*args):
 return sp.check_output(['target/base','checkpoint','portable','living',*args],text=True).strip()
for path in sorted(Path('target').glob('*-*.md/manifest.json')):
 p=path.parent
 model,dtype,_=p.name.split('-',2)
 tensors=json.loads(path.read_text())['tensors']
 assert all(not t.get('transposed',False) for t in tensors)
 model_file=os.environ[model.upper()]
 identity=sp.check_output(['shasum','-a','256',model_file],text=True).split()[0]
 width=64 if model=='qwen' else 128
 shape=dict(identity=identity,dtype=dtype.capitalize(),layers=list(range(len(tensors)//2)),heads=list(range(tensors[0]['embedding']//width)),width=width)
 (p/'geometry').write_text(json.dumps(shape))
 raw=b''
 for i,t in enumerate(tensors):
  assert t['name']==f"cache_{'kv'[i%2]}_l{i//2}"
  b=(p/t['file']).read_bytes()
  assert len(b)==t['active_cells']*t['row_bytes']
  raw+=b
 (p/'raw').write_bytes(raw)
 q('create',p/'lg')
 pin=q('append',p/'lg','new',p/'geometry','128','fast',p/'raw')
 pin=q('seal',p/'lg',pin,p/'base').split()[1]
 (p/'pin').write_text(pin)
 print(p,len(raw),hashlib.sha256(raw).hexdigest(),pin,flush=True)
