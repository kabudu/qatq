"""Screen XOR and sharing opportunities before implementing the format."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path

exe = Path(sys.argv[1]).resolve()
for model in ['doc', 'phi']:
    for ty in ['f16', 'bf16']:
        folder = Path(sys.argv[2]) / f'{model}-{ty}'
        def get(tag):
            with (folder / f'cache_{tag}_l0_s0.{ty}le').open('rb') as f:
                return f.read(2**20)
        k, v = get('k'), get('v')
        assert len(k) == len(v) == 2**20
        with tempfile.TemporaryDirectory() as root:
            def cli(*args):
                return subprocess.check_output([exe,'checkpoint','portable',*args],cwd=root,text=True).strip()
            d = Path(root)
            layout = dict(version=1,identity=dict(runtime='capture',kv_layout='le',
                position_semantics='absolute',model_sha256=hashlib.sha256(model.encode()).hexdigest()),
                spans=[dict(name='k',first_token=0,token_count=512,len=len(k),dtype=ty)])
            (d/'layout').write_text(json.dumps(layout))
            (d/'k').write_bytes(k)
            pin=cli('pack','layout','k','base')
            sparse=bytearray(k)
            for i in range(0,len(k),128):
                sparse[i]^=1
            for case,data in [('copy',k),('suffix',k[:786432]+v[786432:]),('bitflip',sparse),('different',v)]:
                (d/'x').write_bytes(data)
                opts=['--base','base',pin]
                p=cli('pack','layout','x','target',*opts)
                cli('restore','target',p,'out',*opts)
                assert (d/'out').read_bytes()==data
                residual=bytes(a^b for a,b in zip(k,data))
                body=subprocess.check_output(['zstd','-q','-1','-c'],input=residual)
                assert subprocess.check_output(['zstd','-q','-d','-c'],input=body)==residual
                print(model,ty,case,(d/'target').stat().st_size+32,len(body),
                      sum(not any(residual[i:i+65536]) for i in range(0,len(k),65536)))
                for name in ('out','target'):
                    (d/name).unlink()
