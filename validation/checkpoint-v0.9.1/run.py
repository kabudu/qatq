import json,sys,statistics,random,time,subprocess as sp
from pathlib import Path
def call(*args):
    return json.loads(sp.check_output(['target/release/qatq',*args],text=True))
rng=random.Random(91)
for p in sorted(Path('target').glob('*-README.md')):
    if not p.is_dir():continue
    train=p.with_name(p.name.replace('README','CHANGELOG'))
    out=p/sys.argv[1]
    out.mkdir()
    d=out/'training.qdict'
    dp=call('dictionary','train',train/'base',d,'--pin',(train/'pin').read_text())['dictionary_pin']
    pin=(p/'pin').read_text()
    variants={'base':['target/old',p/'base',pin,p/'raw'],'control':['target/new',p/'base',pin,p/'raw']}
    stats={}
    for name in ['fast','small','dict']:
        opts=['--max-size-overhead','2%' if name=='fast' else '0%']
        if name=='dict':opts+=['--dictionary',d,'--dictionary-pin',dp]
        start=time.monotonic()
        r=call('optimize',p/'base',out/name,'--pin',pin,*opts)
        r['encode_ms']=(time.monotonic()-start)*1000
        assert r['selected_bytes']==(out/name).stat().st_size<=r['budget_bytes']
        stats[name]=r
        extra=['--other-dictionary',d] if name=='dict' else []
        assert call('equivalent',p/'base',out/name,'--pin',pin,'--other-pin',r['pin'],*extra)['content_id']==r['content_id']
        if name!='dict':sp.check_output(['target/base','verify',out/name,'--pin',r['pin']])
        variants[name]=['target/new',out/name,r['pin'],p/'raw']+([d] if extra else [])
    samples={k:[] for k in variants}
    for _ in range(15):
        names=list(variants)
        rng.shuffle(names)
        for k in names:
            t=list(map(int,sp.check_output(variants[k],text=True).split()))
            samples[k].append(t)
    med=statistics.median
    times={k:[med(t[1:])/1e6 for t in v] for k,v in samples.items()}
    delta=sorted(100*(1-a/b) for a,b in zip(times['fast'],times['base']))
    print(json.dumps(dict(case=p.name,stats=stats,samples=samples,median_ms={k:med(v) for k,v in times.items()},paired_pct=[delta[i] for i in [3,7,11]])),flush=True)
