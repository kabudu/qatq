import csv
from statistics import median
from pathlib import Path
from collections import defaultdict

data=defaultdict(list)
with Path(__file__).with_name('operations.csv').open() as f:
    for _,seed,dtype,case,r,*metrics in csv.reader(f):
        data[dtype,case].append(list(map(int,metrics)))
assert len(data)==10
print("medians: dtype case direct_us range_us range_blocks payload_B diff2_us decoded compose_us rebase_us apply_us")
for key,rows in data.items():
    assert len(rows)==25
    print(*key,*(median(col) for col in zip(*rows)))
