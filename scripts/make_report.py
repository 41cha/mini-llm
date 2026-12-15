"""Aggregate runs/*/result.json -> reports/results.md + loss-curve plots."""
import glob, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = {}
for p in sorted(glob.glob(os.path.join(root, "runs", "*", "result.json"))):
    runs[os.path.basename(os.path.dirname(p))] = json.load(open(p))

rows = ["| run | data | params | active | val ppl | test ppl | test bpc | task A (cont.) | task B (order) | train s |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for n, r in runs.items():
    rows.append(f"| {n} | {r['data']} | {r['params']/1e6:.2f}M | {r['active_params']/1e6:.2f}M | {r['val_ppl']:.2f} | "
                f"{r.get('test_ppl', float('nan')):.2f} | {r.get('test_bpc', float('nan')):.3f} | "
                f"{r.get('task_continuation_acc', float('nan')):.2f} | {r.get('task_wordorder_acc', float('nan')):.2f} | "
                f"{r['train_time_s']:.0f} |")
os.makedirs(os.path.join(root, "reports"), exist_ok=True)
open(os.path.join(root, "reports", "results.md"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
print("\n".join(rows))

for data in sorted({r["data"] for r in runs.values()}):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, r in runs.items():
        if r["data"] != data: continue
        L = [json.loads(l) for l in open(os.path.join(root, "runs", n, "log.jsonl"))]
        ax[0].plot([x["tokens"] / 1e6 for x in L], [x["val"] for x in L], label=n)
        ax[1].plot([x["time"] for x in L], [x["val"] for x in L], label=n)
    for a, xl in zip(ax, ["training tokens (M)  [equal-token budget]", "wall-clock s  [equal-time view]"]):
        a.set_xlabel(xl); a.set_ylabel("val loss"); a.set_ylim(top=5.5); a.grid(alpha=.3)
    ax[0].legend(fontsize=7); fig.suptitle(data); fig.tight_layout()
    fig.savefig(os.path.join(root, "reports", f"curves_{data}.png"), dpi=120)
