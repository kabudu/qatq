"""Run in the living evidence directory. Times in ms, percentages vs PB01."""
from pathlib import Path
from statistics import median
import math
rows=[]
for n in (1,2,3):
    source=Path(f"resume{n}.txt").read_text().splitlines()
    table=[tuple(map(int,line.split(","))) for line in source[2:]]
    assert len(table)==576 and {r[4] for r in table}=={64151}
    assert len({r[:3] for r in table})==576
    rows.extend(r for r in table if r[1]>=6)
for j in (1,2,3,4):
    groups=[sorted(t/1000 for jobs,r,arm,t,_ in rows if j==jobs and arm==i) for i in range(6)]
    assert all(len(g)==54 for g in groups)
    med=[median(g) for g in groups]
    print(j,"median",*(round(x,3) for x in med),"p95",*(g[math.ceil(.95*len(g))-1] for g in groups))
    print("relative to PB, eager and parallel PB",*(round(med[i]/med[2],3) for i in (0,1,5)))
def save(x,y):return round(100*(1-y/x),3)
data=[l.split() for l in Path("compare.txt").read_text().splitlines()]
for ty in ("f16","bf16"):
    def get(kind):return [r[2:] for r in data if r[:2]==[kind,ty]]
    for dense in ("false","true"):
        a=[r for r in get("solo") if r[1]==dense]
        print(ty,dense,"solo",save(sum(int(r[2]) for r in a),sum(int(r[3]) for r in a)),"write_ms",median(int(r[5]) for r in a)/1000)
    for prefix,full,linked,new in get("fork"):
        print(ty,prefix,"fork",save(int(full),int(new)),save(int(linked),int(new)))
    a=get("append")
    assert len(a)==16
    old,dep,new=[sum(int(r[i]) for r in a) for i in [1,2,3]]
    o,b=map(int,get("initial")[0])
    print(ty,"append",save(old,new),save(dep,new),"incl root",save(old+o,new+b),save(dep+o,new+b),"ms",median(int(r[4]) for r in a)/1000)
first=[tuple(map(int,line.split(","))) for line in Path("first-layer.txt").read_text().splitlines()[2:]]
assert len(first)==96
print("first layer ms",*(median(t for jobs,r,t in first if r>=6 and jobs==j)/1000 for j in range(1,5)))
