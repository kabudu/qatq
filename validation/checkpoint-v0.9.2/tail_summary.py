import sys,json,statistics as st
p,*samples=map(json.loads,open(sys.argv[1]))
assert len(samples)==240
print("adaptive",p["adaptive"],"decode amplification",p["efficiency"]["selected"]["window_decode_amplification"])
for k in ["old","control","next"]:
    a=[s[k] for s in samples]
    print(k,"ns median",st.median(a),"p95",round(st.quantiles(a,n=100,method="inclusive")[94]))
for k in ["old","control"]:
    savings=[100*(1-s["next"]/s[k]) for s in samples]
    print("vs",k,"median paired time saved %",round(st.median(savings),2))
