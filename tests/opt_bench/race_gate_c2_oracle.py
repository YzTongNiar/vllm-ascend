import importlib, inspect, json, os, statistics, sys
from pathlib import Path
import torch, torch_npu
from torch.nn.functional import linear

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
torch.npu.set_device(0)
torch.set_grad_enabled(False)
torch.manual_seed(20261223)
WARM, ITERS, BLOCKS = 50, 300, 5
ABS = float(os.getenv("RACE_MAX_ABS", "1e-5"))
REL = float(os.getenv("RACE_REL_L2", "1e-4"))
modules, rows, skipped = {}, [], []
for horse in "AB":
    pkg = f"vllm_ascend.ops.tree_race_{horse.lower()}.kernels"
    try:
        modules[horse] = importlib.import_module(pkg)
    except ModuleNotFoundError as e:
        if not (e.name == pkg or pkg.startswith(e.name + ".")): raise
        skipped.append(pkg)
torch.npu.matmul.allow_hf32 = False
aliases = {"gate": ("gate", "router_gate", "gate_mm", "gate_forward"),
           "c2": ("c2", "c2_fused", "c2_compress", "c2_forward"),
           "dspark": ("dspark", "dspark_mm", "dspark_forward")}

def bind(fn, x, w, op):
    args = (x, w)
    if op == "c2":
        try: inspect.signature(fn).bind(x, w)
        except TypeError: args = (x, *w.chunk(2))
        except ValueError: pass
    def run():
        y = fn(*args)
        return torch.cat(y, -1) if isinstance(y, (tuple, list)) else y
    return run

def bench(fs):
    times = {k: [] for k in fs}
    for f in fs.values():
        for _ in range(WARM): f()
    torch.npu.synchronize()
    for _ in range(BLOCKS):
        for k in [*fs, *reversed(fs)]:
            a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(ITERS // 2): fs[k]()
            b.record()
            torch.npu.synchronize()
            times[k].append(a.elapsed_time(b) * 2000 / ITERS)
    return times

def check(y, ref, gate):
    y = y.detach().cpu().double()
    if y.shape != ref.shape or not torch.isfinite(y).all(): raise ValueError("shape/nonfinite")
    delta = y - ref
    ma, rel = delta.abs().max().item(), (delta.norm()/ref.norm().clamp_min(1e-30)).item()
    ordered = same = None
    if gate:
        a, b = y.topk(6).indices, ref.topk(6).indices
        ordered = (a == b).all(1).double().mean().item()
        same = (a.sort(1).values == b.sort(1).values).all(1).double().mean().item()
    return dict(max_abs=ma, rel_l2=rel, top6_ordered_match=ordered,
                top6_set_match=same, passed=ma <= ABS and rel <= REL
                and (not gate or ordered == same == 1.0))

for op, n in (("gate", 384), ("c2", 1024), ("dspark", 128)):
    for width in ((7,) if op == "dspark" else (8, 9, 11, 13, 16)):
        for gap in ((0, 1e-3, 5e-4) if op == "gate" else (0,)):
            x, w = torch.randn(width, 5120), torch.randn(n, 5120)/5120**0.5
            if gap:
                x[:, :width] = torch.eye(width)
                target = torch.tensor([11, 10, 9, 8, 7, 6, 6-gap], dtype=torch.float64)
                w[:7, :width] = (target - linear(x[:, width:].double(), w[:7, width:].double())).T
            ref = linear(x.double(), w.double())
            if gap: assert ((ref.topk(7).values[:, 5:].diff().abs()-gap).abs() < 2e-6).all()
            cpu = check(linear(x, w), ref, op == "gate")
            X, W = x.npu(), w.npu()
            fs = {"FP32": bind(linear, X, W, op)}
            for h, m in modules.items():
                fn = next((getattr(m, k) for k in aliases[op] if callable(getattr(m, k, None))), None)
                if fn: fs[h] = bind(fn, X.clone(), W.clone(), op)
                elif f"{h}/{op}" not in skipped: skipped.append(f"{h}/{op}")
            results = {}
            for h, f in fs.items():
                try: results[h] = check(f(), ref, op == "gate")
                except Exception as e: results[h] = dict(passed=False, error=str(e))
            ts = bench({h:f for h,f in fs.items() if results[h]["passed"]}) if not gap else {}
            for h, r in results.items():
                t = ts.get(h, [])
                rows.append(dict(op=op, W=width, gap=gap, impl=h, cpu32=cpu,
                                 us=statistics.median(t) if t else None, samples_us=t, **r))

print("|Op|W|Gap|Impl|Ordered|Set|Max abs|Rel L2|us|Gate|")
print("|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
fmt = lambda v: "—" if v is None else f"{v:.6g}"
for r in rows:
    vals = [fmt(r.get(k)) for k in ("top6_ordered_match","top6_set_match","max_abs","rel_l2","us")]
    print(f"|{r['op']}|{r['W']}|{r['gap']}|{r['impl']}|{'|'.join(vals)}|{'PASS' if r['passed'] else 'FAIL'}|")
winners = {}
print("\n|Op|Winner|Sum of median us|\n|---|---|---:|")
for op in aliases:
    scores = {}
    for h in ["FP32", *modules]:
        rr = [r for r in rows if r["op"] == op and r["impl"] == h]
        if rr and all(r["passed"] for r in rr): scores[h] = sum(r["us"] or 0 for r in rr)
    win = min(scores, key=scores.get) if scores else "NONE"
    winners[op] = dict(winner=win, scores=scores)
    print(f"|{op}|{win}|{fmt(scores.get(win))}|")
out = Path(__file__).with_suffix(".json")
out.write_text(json.dumps(dict(rows=rows, winners=winners, skipped=skipped,
    warmup=WARM, iters=ITERS, blocks=BLOCKS, max_abs=ABS, rel_l2=REL), indent=2))
print("Receipt:", out, "Skipped:", skipped)
sys.exit(int(any(not r["passed"] for r in rows)))
