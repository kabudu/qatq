"""Cross-check fresh captures against prior KV, model and prompt tokenization."""
import ast
from pathlib import Path
import sys

folder = Path(sys.argv[1])
prior = Path(__file__).resolve().parent.parent / 'validation' / 'verified.txt'
for line in prior.read_text().splitlines():
    fixture, model, weights, raw = line.split()[:4]
    expected = ' '.join((fixture,model,weights,raw))
    evidence = set()
    for seed in range(3):
        lines = (folder / f'{model}-{seed}.log').read_text().splitlines()
        def single(prefix):
            value, = (x for x in lines if x.startswith(prefix))
            return value
        capture = single('fixture ')
        assert capture.startswith(expected+' ')
        blocks = single('blocks ')
        tokens = single('tokenized ').split()[1]
        assert tokens==line.split()[-1]
        sizes = ast.literal_eval(capture[len(expected):].strip())
        prev = ast.literal_eval(line.split('[',1)[1].split(']',1)[0])
        for i in (0,2,4,5,6):
            assert sizes[i]==prev[i]
        evidence.add((capture,blocks,tokens,single('selection ')))
    only, = evidence
    print(*only,sep='\n')
