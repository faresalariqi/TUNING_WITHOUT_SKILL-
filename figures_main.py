"""Figures 2-5 regenerated from the single-environment re-run (style of the original figures)."""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

COL = {"KNN": "#0173b2", "RF": "#029e73", "GBM": "#d55e00", "ANN": "#cc78bc"}
MK = {"KNN": "o", "RF": "s", "GBM": "^", "ANN": "D"}
NAME = {"KNN": "KNN", "RF": "RF", "GBM": "GBM (XGBoost)", "ANN": "ANN (MLP)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
ST = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/r2/stats_repro"
RUN = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/r2/runs/repro_s42"
OUT = sys.argv[3] if len(sys.argv) > 3 else "/home/claude/r2/figs"
ORDER = ["AAPL", "AMZN", "JNJ", "JPM", "MSFT", "NVDA", "TSLA", "XOM", "EEM", "IWM", "QQQ", "SPY", "XU100.IS", "^GDAXI",
         "TLT", "GLD", "USO", "BTC-USD", "ETH-USD"]
T4 = pd.read_csv(f"{ST}/table4.csv", index_col=0); M = pd.read_csv(f"{ST}/metrics_by_asset.csv")
TT = pd.read_csv(f"{ST}/per_asset_tests.csv"); T5 = pd.read_csv(f"{ST}/table5_tuning.csv").set_index("model")
C = pd.read_csv(f"{RUN}/chosen_params.csv")
up_acc = T4.loc["AlwaysUp", "acc"]

def fig2():
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=150)
    rows = [("Persist", None)] + [(m, "def") for m in COL]; yt, yl = [], []
    y = 0
    r = T4.loc["Persist"]; ax.errorbar(r.acc, y, xerr=[[r.acc - r.acc_ci_lo], [r.acc_ci_hi - r.acc]], fmt="o", color="#666",
                                       ms=9, capsize=4, lw=1.6); yt.append(y); yl.append("Persistence (sign of r$_{t-1}$)")
    for m in COL:
        y -= 1.0
        for k, dy, face in (("def", 0.13, "white"), ("tuned", -0.13, COL[m])):
            r = T4.loc[f"{m}_{k}"]
            ax.errorbar(r.acc, y + dy, xerr=[[r.acc - r.acc_ci_lo], [r.acc_ci_hi - r.acc]], fmt=MK[m], color=COL[m],
                        mfc=face, mec=COL[m], mew=2, ms=9, capsize=4, lw=1.6)
        yt.append(y); yl.append(NAME[m])
    ax.axvline(0.5, color="#666", ls=":", lw=1.5); ax.text(0.5, 0.62, "coin flip", ha="center", color="#666", fontsize=11)
    ax.axvline(up_acc, color="#222", ls="--", lw=1.6)
    ax.text(up_acc + 0.0008, 0.45, f'always "up"\n({100 * up_acc:.1f}%)', fontsize=11, va="bottom")
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(y - 0.5, 0.5)
    ax.grid(axis="x", color="#d9d9d9"); ax.set_axisbelow(True)
    ax.set_xlabel("Mean out-of-sample accuracy across 19 assets (95% asset-clustered block-bootstrap CI)")
    ax.scatter([], [], marker="o", facecolor="white", edgecolor="#222", s=90, lw=2, label="default")
    ax.scatter([], [], marker="o", color="#222", s=90, label="tuned")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_accuracy.png", dpi=300); plt.close(fig)

def fig3():
    cols = [f"{m}_{k}" for m in COL for k in ("def", "tuned")]
    V = M.pivot(index="asset", columns="method", values="mcc").loc[ORDER, cols]
    S = TT.pivot(index="asset", columns="method", values="p_pt").loc[ORDER, cols]
    fig, ax = plt.subplots(figsize=(9.6, 7.4), dpi=150)
    lim = max(0.12, np.abs(V.values).max())
    im = ax.imshow(V.values, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V.values[i, j]; star = "*" if S.values[i, j] < 0.05 else ""
            ax.text(j, i, f"{v:+.2f}".replace("0.", ".").replace("-", "−") + star, ha="center", va="center",
                    fontsize=10, color="white" if abs(v) > 0.7 * lim else "#222")
    for b in (7.5, 13.5, 14.5, 16.5): ax.axhline(b, color="white", lw=4)
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("_def", " (d)").replace("_tuned", " (t)") for c in cols],
                                                        rotation=45, ha="right")
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Matthews correlation (MCC)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_mcc.png", dpi=300); plt.close(fig)

def fig4():
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150); rng = np.random.default_rng(1)
    for i, m in enumerate(COL):
        d = 100 * (M[M.method == f"{m}_tuned"].set_index("asset").bacc - M[M.method == f"{m}_def"].set_index("asset").bacc)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, color=COL[m], marker=MK[m], s=34, alpha=0.85)
        ax.hlines(d.mean(), i - 0.25, i + 0.25, color="#222", lw=2.4)
        ax.text(i, 7.9, f"mean {d.mean():+.2f} pp\nWilcoxon p = {T5.loc[m, 'wilcoxon_p']:.2f}".replace("-", "−"),
                ha="center", fontsize=10)
    ax.axhline(0, color="#666", ls=":", lw=1.4)
    ax.set_xticks(range(4)); ax.set_xticklabels(list(COL)); ax.set_ylim(-9.5, 9.8)
    ax.set_ylabel("Δ balanced accuracy\n(tuned − default), pp"); ax.grid(axis="y", color="#e3e3e3"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_tuning.png", dpi=300); plt.close(fig)

def fig5():
    g = C.groupby("model")[["inner_bacc", "outer_bacc_tuned", "default_inner_bacc", "outer_bacc_def"]].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]; w = 0.2
    for i, m in enumerate(COL):
        ax.bar(i - 1.5 * w, g.loc[m, "default_inner_bacc"], w, color="white", edgecolor="#9a9a9a", lw=1.6)
        ax.bar(i - 0.5 * w, g.loc[m, "outer_bacc_def"], w, color="white", edgecolor=COL[m], lw=1.8)
        ax.bar(i + 0.5 * w, g.loc[m, "inner_bacc"], w, color="#bdbdbd")
        ax.bar(i + 1.5 * w, g.loc[m, "outer_bacc_tuned"], w, color=COL[m])
    ax.axhline(50, color="#222", ls=":", lw=1.4); ax.set_ylim(48, 55); ax.set_xticks(range(4)); ax.set_xticklabels(list(COL))
    ax.set_ylabel("Mean balanced accuracy (%)"); ax.set_title("(a) Inner CV vs outer test: default and selected configuration", fontsize=12, loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor="#9a9a9a", label="default, inner CV"),
                       Patch(facecolor="white", edgecolor="#444", label="default, outer test"),
                       Patch(facecolor="#bdbdbd", label="selected, inner CV"),
                       Patch(facecolor="#444", label="selected, outer test")], frameon=False, fontsize=10, ncol=2, loc="upper left")
    ax = axes[1]; w = 0.36
    for i, m in enumerate(COL):
        ax.bar(i - w / 2, 100 * T4.loc[f"{m}_def", "up_pred"], w, color="white", edgecolor=COL[m], lw=2)
        ax.bar(i + w / 2, 100 * T4.loc[f"{m}_tuned", "up_pred"], w, color=COL[m])
    act = 100 * json.load(open(f"{ST}/summary.json"))["up_share_oos"]
    ax.axhline(act, color="#222", ls="--", lw=1.6); ax.text(-0.45, act - 2.2, f"actual up-share ({act:.1f}%)", fontsize=11)
    ax.set_ylim(40, 75); ax.set_xticks(range(4)); ax.set_xticklabels(list(COL)); ax.set_ylabel('Days predicted "up" (%)')
    ax.set_title('(b) Bias towards "up" (open = default, filled = tuned)', fontsize=12, loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_selection.png", dpi=300); plt.close(fig)

if __name__ == "__main__":
    for f in (fig2, fig3, fig4, fig5): f()
    print("done")
