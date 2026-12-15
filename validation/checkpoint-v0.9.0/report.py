"""Summarise in-process paired trials. Use Python 3.10+ with assertions."""
import csv
import random
from pathlib import Path
from statistics import median

root=Path(__file__).parent
rng=random.Random(4731)
data={}
for run in range(1,6):
    with (root/f'run{run}.csv').open() as f:
        for seed,dtype,case,r,arm,size,us in csv.reader(f):
            assert int(seed)==run
            row=data.setdefault((dtype,case),{}).setdefault((run,r),{})
            assert int(arm) not in row
            row[int(arm)]=(int(size),float(us)/1000)
assert len(data)==10
print('dtype case arm bytes size% encode_ms restore_ms speedup paired_ms lo hi')
for (dtype,case),rows in data.items():
    assert len(rows)==30
    keys=[(run,str(i)) for run in range(1,6) for i in range(5)]
    draws=[[k for j in rng.choices([0,5,10,15,20],k=5) for k in rng.choices(keys[j:j+5],k=5)] for _ in range(3000)]
    for arm,label in enumerate(['PB01','CL01','trained']):
        sizes={r[arm][0] for r in rows.values()}
        assert len(sizes)==1
        size=sizes.pop()
        enc=median(rows[run,'encode'][arm][1] for run in range(1,6))
        wall=median(rows[k][arm][1] for k in keys)
        base=median(rows[k][0][1] for k in keys)
        diff={k:rows[k][arm][1]-rows[k][0][1] for k in keys}
        sims=sorted(median(diff[k] for k in draw) for draw in draws)
        print(dtype,case,label,size,*(round(x,3) for x in
              [100*(size/rows[keys[0]][0][0]-1),enc,wall,base/wall,median(diff.values()),sims[75],sims[2924]]))
