"""Validate complete crossed observations before reporting medians and nearest-rank p95."""
import csv
from pathlib import Path
from statistics import median
from math import ceil
import sys

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
for model in ('qwen','phi','smol'):
    obs, tokens, sizes, pages = {},set(),{},{}
    for seed in range(3):
        with (folder/f'{model}-{seed}.csv').open() as f:
            table=list(csv.reader(f))
            assert len(table)==210
            for i,row in enumerate(table):
                if i%14<7:
                    assert table[i+7][3]==row[3] and table[i+7][4]!=row[4]
                assert row[4] in ("true","false")
                m,s,r,a,cold,us,token,pre,post,disk,n=row
                s,r,a,us,pre,post,disk,n=map(int,(s,r,a,us,pre,post,disk,n))
                assert m==model and s==seed and cold in ('true','false') and us>0
                key=s,r,a,cold=='true'
                assert key not in obs
                tokens.add(token)
                assert sizes.setdefault(a,n)==n
                assert pages.setdefault(a,post)==post
                assert post*16384>=n
                if a==6:
                    assert n==pre==post==0
                elif cold=='true':
                    assert pre==0 and disk>=n>0,row
                else:
                    assert pre==post>0,row
                obs[key]=us,disk
    assert len(tokens)==1
    assert set(obs)=={(s,r,a,c) for s in range(3) for r in range(15) for a in range(7) for c in [False,True]}
    assert sizes[3]<=min(sizes[0],sizes[1])
    print(model,'single PB / sealed / loose LG / adaptive / raw file / sharded PB / resident')
    print('bytes',*[sizes[i] for i in range(7)])
    print('size reduction vs single PB, including 32 bytes per pin',
          *(f'{100*(1-(sizes[i]+32)/(sizes[0]+32)):.2f}%' for i in (1,3)))
    for cold in (False,True):
        x=[[obs[s,r,a,cold][0]/1000 for s in range(3) for r in range(1,15)] for a in range(7)]
        med=[median(v) for v in x]
        reads=[v[1] for k,v in obs.items() if k[1]>0 and k[3]==cold and k[2]!=6]
        print('cold' if cold else 'warm','disk read bytes min/max, zero count',min(reads),max(reads),reads.count(0))
        print('median ms',*(f'{m:.3f}' for m in med))
        print('p95 ms',*(f'{sorted(v)[ceil(len(v)*.95)-1]:.3f}' for v in x))
        for candidate in (1,3):
            for a in (0,5,2,4):
                ratios=[median(x[a][j:j+14])/median(x[candidate][j:j+14]) for j in range(0,42,14)]
                wins=sum(v<t for v,t in zip(x[candidate],x[a]))
                print(f'arm {candidate}, baseline {a} speedup {med[a]/med[candidate]:.3f}x, matched wins {wins}/42, process range {min(ratios):.3f}..{max(ratios):.3f}')
