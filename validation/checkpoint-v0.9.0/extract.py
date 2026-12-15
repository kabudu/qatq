"""Extract verified tensor boundaries from b8640 sequence files."""
from pathlib import Path
import runpy, json, hashlib

index=runpy.run_path('adapters/llama-cpp/checkpoint_layout.py')['index']
model='3c168af1dea0a414299c7d9077e100ac763370e5a98b3c53801a958a47f0a5db'
d=Path('target/data')
for ty in ('f16','bf16'):
    for i in range(22):
        with (d/f'{ty}{i}.seq').open('rb') as f:
            layout=index(f,model,512)
            layout['identity']['runtime']='llama.cpp-b8640'
            f.seek(12)
            tokens=f.read(2048)
            if i==0: first=tokens
            if 6<=i<=10: assert first[:1536]!=tokens[:1536]
            else: assert first[:1536]==tokens[:1536] and (first==tokens)==(i<2)
            f.seek(0)
            selected=[]
            buf=bytearray()
            for s in layout['spans']:
                if s['name'] in ['k.layer.0','k.layer.15','v.layer.0','v.layer.15']:
                    assert s['dtype']==ty and s['len']==1048576
                    selected.append(s)
                    buf.extend(f.read(s['len']))
                else:f.seek(s['len'],1)
            layout['spans']=selected
            assert len(buf)==4194304
            if not i:(d/ty).write_text(json.dumps(layout))
            assert json.loads((d/ty).read_text())==layout
            (d/f'{ty}{i}').write_bytes(buf)
            print(ty,i,hashlib.sha256(buf).hexdigest())
