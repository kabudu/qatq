import json,sys
from statistics import median,quantiles
def summary(pairs):
    x=[100*(1-b/a) for a,b in pairs]
    lo,_,hi=quantiles(x,n=4,method="inclusive")
    return "%.1f [%.1f,%.1f]"%(median(x),lo,hi)
for line in open(sys.argv[1]):
    r=json.loads(line)
    p=r["plan"]
    s=r["samples"]
    def mix(x):
        return (9*x[1]+x[3])/10
    def stat(f):
        return summary([(f(i['base']),f(i['next'])) for i in s])
    print(r["name"].split("-README")[0],r["seed"],p["adaptive"],"size saved %.2f"%(100*(1-p['selected_bytes']/p["input_bytes"])),"mixed",stat(mix),"shifted",stat(lambda x:x[2]),"full",summary([(i["old"][0],i["next"][0]) for i in s]),"sparse",summary([(i["v091"],i["incremental"]) for i in r["sparse"]]))
