"""Fail closed when benchmark inputs drift from the archived v0.9.1 set."""
import hashlib,json
models={'phi': '3c168af1dea0a414299c7d9077e100ac763370e5a98b3c53801a958a47f0a5db', 'qwen': '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'}
from pathlib import Path

seen=set()
for line in Path("validation/checkpoint-v0.9.1/captures.txt").read_text().splitlines():
    if "-README.md " not in line and "-CHANGELOG.md " not in line:
        continue
    path,length,raw,_pin,*_=line.split()
    d=Path(path)
    assert (d/"raw").stat().st_size==int(length)
    assert hashlib.sha256((d/"raw").read_bytes()).hexdigest()==raw
    model,dtype,_=d.name.split("-",2)
    layers,heads,width={"phi":(32,8,128),"qwen":(24,2,64)}[model]
    assert json.loads((d/"geometry").read_text())==dict(identity=models[model],layers=list(range(layers)),heads=list(range(heads)),width=width,dtype=dtype.capitalize())
    seen.add(d)
assert len(seen)==8
print("Verified eight raw captures and geometry files")
