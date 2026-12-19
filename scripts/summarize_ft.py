"""Print mean of last 5 epochs (acc, macro-F1, QWK) for fine-tune run dirs given as args."""
import json, sys
for d in sys.argv[1:]:
    try: L = [json.loads(l) for l in open(f"{d}/log.jsonl")]
    except FileNotFoundError: print(f"{d:36s} (no log)"); continue
    L = [l for l in L if "macro_f1" in l][-5:]
    if not L: print(f"{d:36s} (running)"); continue
    f = lambda k: sum(l[k] for l in L) / len(L)
    print(f"{d:36s} ep={L[-1]['epoch']:2d} acc={f('acc'):.3f} mF1={f('macro_f1'):.3f} qwk={f('qwk'):.3f}")
