import sqlite3, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
db, out = sys.argv[1], sys.argv[2]
c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
def series(name, key):
    r = c.execute("select run_uuid from runs where name=?", (name,)).fetchone()[0]
    return c.execute("select step,value from metrics where run_uuid=? and key=? order by step", (r, key)).fetchall()
col = {"crf": "#1f5fbf", "softmax": "#d9531e"}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25))
for head in ("crf", "softmax"):
    for s, ls in zip(range(3), ("-", "--", ":")):
        n = f"{head}-seed{s}"
        lo = series(n, "train_loss"); va = series(n, "val_acc_all")
        a = ax[0] if head == "crf" else ax[1]
        a.plot([x for x, _ in lo], [y for _, y in lo], ls, color=col[head], lw=1.1, label=f"seed {s}")
        ax[2].plot([x for x, _ in va], [100*y for _, y in va], ls, color=col[head], lw=1.1,
                   label=f"{'CRF' if head=='crf' else 'softmax'} s{s}")
        best = max(va, key=lambda t: t[1]); ax[2].plot(best[0], 100*best[1], "o", color=col[head], ms=3)
ax[0].set_title("CRF head: train NLL / sentence", fontsize=8)
ax[1].set_title("Softmax head: train CE / syllable", fontsize=8)
ax[2].set_title("Validation accuracy (%)", fontsize=8)
ax[2].set_ylim(90, 94); 
for a in ax:
    a.set_xlabel("epoch", fontsize=8); a.tick_params(labelsize=7); a.grid(alpha=.3)

for a in ax[:2]:
    a.set_yscale("log"); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); a.set_yticks([v for v in (0.05,0.1,0.2,0.4,1,2,4,10) if (a is ax[0]) == (v>=1)])
ax[0].legend(fontsize=6, frameon=False); ax[2].legend(fontsize=5.5, frameon=False, ncol=2, loc="lower right")
fig.tight_layout(pad=0.4)
fig.savefig(out, bbox_inches="tight")
