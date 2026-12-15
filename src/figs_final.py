import os
import numpy as np, pandas as pd, json, sys, textwrap, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams["mathtext.fontset"] = "dejavuserif"; plt.rcParams["font.family"] = "DejaVu Serif"; plt.rcParams["axes.spines.top"] = False; plt.rcParams["axes.spines.right"] = False
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from perm import *
from adkacopp import generate_financial_dataset
OUT = "out/"; F = "out/figs/"; D = json.load(open("out/data_new.json")); N = D["N"]
def save(fig, name): fig.savefig(F + name, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
def box(ax, x, y, w, h, text, fc="#E8EEF7", ec="#2B4C7E", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.10", fc=fc, ec=ec, lw=1.2))
    if text: ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.4)
def arr(ax, x1, y1, x2, y2, c="#2B4C7E"): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=c))
order = ["Auto MPG", "Breast cancer", "Diabetes", "Wine", "CASC (Census)", "Artificial (paper)", "Simulated healthcare", "Diamonds (3000-row sample)", "Simulated financial"]
lab = {"Diamonds (3000-row sample)": "Diamonds (sample)"}; L = lambda s: lab.get(s, s)
PS_ = [0.02, 0.05, 0.10, 0.25]
# ============ Chapter 3 ============
fig, ax = plt.subplots(figsize=(10.5, 9.4)); ax.set_xlim(0, 10.5); ax.set_ylim(0, 9.4); ax.axis("off")
def layer(y, h, label, c): ax.add_patch(Rectangle((0.05, y), 10.4, h, fc=c, ec="none", alpha=0.40)); ax.text(10.35, y + h - 0.1, label, fontsize=8.5, fontstyle="italic", va="top", ha="right", color="#374151")
layer(7.9, 1.4, "Input layer", "#DBEAFE"); layer(5.0, 2.7, "Allocation layer", "#DCFCE7"); layer(2.85, 1.95, "Generation layer", "#FEF3C7"); layer(0.05, 2.6, "Evaluation layer", "#F3E8FF")
box(ax, 0.5, 8.1, 4.3, 0.75, "Datasets: paper's artificial data, CASC,\nsimulated and public benchmark tables", fs=8.2); box(ax, 5.3, 8.1, 4.7, 0.75, "Numeric attribute selection\n$X$: $n$ records × $m$ attributes", fs=8.4); arr(ax, 4.8, 8.47, 5.3, 8.47); arr(ax, 7.65, 8.1, 5.25, 7.35)
box(ax, 1.4, 6.75, 7.7, 0.6, "C1  Data profiler: Spearman matrix $R_s$ · dependence-free share · (optional gate)", fs=8.4)
box(ax, 0.4, 5.3, 4.6, 0.75, "C2  Importance scorer →\nC3  Tertile allocator, entropy-balanced   (Ad-k)", fc="#E7F3E8", ec="#2E7D32", fs=8.1); box(ax, 5.5, 5.3, 4.6, 0.75, "C4  Strong-pair partitioner,\nentropy-balanced   (CP-Perm)", fc="#FFF1DC", ec="#B26A00", fs=8.1)
arr(ax, 3.6, 6.75, 2.7, 6.05); arr(ax, 6.9, 6.75, 7.8, 6.05)
box(ax, 2.9, 4.0, 4.7, 0.6, "Block-size vector  $k = (k_1, \\ldots, k_m)$", bold=True, fc="#DCE6F2", fs=9); arr(ax, 2.7, 5.3, 4.2, 4.6); arr(ax, 7.8, 5.3, 6.3, 4.6)
box(ax, 0.6, 3.05, 4.0, 0.7, "Value generator: sample each attribute's\nmarginal (or reuse original values)", fc="#FEF3C7", ec="#B45309", fs=8); box(ax, 4.9, 3.05, 4.9, 0.7, "C5  Rank-subset permutation (Algorithm 2) →\nsynthetic table $Y$", fc="#FEF3C7", ec="#B45309", fs=8.2); arr(ax, 5.25, 4.0, 7.3, 3.75); arr(ax, 4.6, 3.4, 4.9, 3.4)
xs = [0.3, 2.85, 5.4, 7.95]; labs = ["C6  Metric engine\nrank CPE · strong-pair error\nUM · $U$ · CM3", "C7  Equal-entropy comparator\nuniform · random · reverse", "C8  Attack and downstream suite\nmembership · inference · linkage\ntrain-on-synthetic test", "C9  Statistical analyser\npaired $t$ · $d_z$"]
for x0, l in zip(xs, labs): box(ax, x0, 1.45, 2.3, 0.95, l, fc="#F3E8FF", ec="#7E22CE", fs=7.3); arr(ax, 7.3, 3.05, x0 + 1.15, 2.4)
box(ax, 1.5, 0.2, 7.5, 0.7, "Outputs: result tables · figures · raw per-run records (CSV) · reproducibility scripts", fc="#EEF5EE", ec="#2E7D32", fs=8.4)
for x0 in xs: arr(ax, x0 + 1.15, 1.45, min(max(x0 + 1.15, 2.2), 8.3), 0.9)
save(fig, "fig3_1_architecture.png")
fig, ax = plt.subplots(figsize=(10.8, 5.0)); ax.set_xlim(0, 10.8); ax.set_ylim(0, 5.0); ax.axis("off")
box(ax, 0.1, 3.5, 2.0, 1.1, "Spearman matrix\n$R_s$", fs=8.5); box(ax, 0.1, 1.8, 2.0, 1.1, "Variance vector\n$(v_1, \\ldots, v_m)$", fs=8.5)
box(ax, 2.5, 3.5, 2.5, 1.1, "Centrality\n$c_j = \\sum_i |\\rho^s_{ij}| - 1$", fs=8, fc="#E7F3E8", ec="#2E7D32"); box(ax, 2.5, 1.8, 2.5, 1.1, "Information\n$g_j = v_j / \\max_i v_i$", fs=8, fc="#E7F3E8", ec="#2E7D32"); arr(ax, 2.1, 4.05, 2.5, 4.05); arr(ax, 2.1, 2.35, 2.5, 2.35)
box(ax, 5.4, 3.5, 2.3, 1.1, "Normalise\n$\\tilde{c}_j = c_j / \\max_i c_i$", fs=8); arr(ax, 5.0, 4.05, 5.4, 4.05); box(ax, 5.4, 1.8, 2.3, 1.1, "Composite score\n$s_j = \\alpha\\tilde{c}_j + (1-\\alpha)g_j$", fs=7.8, fc="#DCE6F2"); arr(ax, 6.55, 3.5, 6.55, 2.9); arr(ax, 5.0, 2.35, 5.4, 2.35)
box(ax, 8.0, 1.8, 2.7, 1.1, "Tertiles of $s$ (order statistics\nat $\\lfloor m/3 \\rfloor$, $\\lfloor 2m/3 \\rfloor$)", fs=7.6); arr(ax, 7.7, 2.35, 8.0, 2.35)
box(ax, 7.6, 0.1, 3.1, 1.3, "top third: $k_{hi}=\\mathrm{round}(0.6\\,k_b)$   middle: $k_b$\nbottom third: $k_{lo}$ chosen so that\nmean $\\log_2 k$ = $\\log_2 k_b$ (entropy-balanced)", fs=7.2, fc="#FEF3C7", ec="#B45309"); arr(ax, 9.35, 1.8, 9.35, 1.4)
ax.text(0.1, 0.55, "Components C2 and C3 of Ad-k", fontsize=8.5, fontstyle="italic"); save(fig, "fig3_2_adk.png")
fd = generate_financial_dataset(n=1000, random_state=42); Rm = np.abs(spearman_corr(fd.values.astype(float))); names = list(fd.columns); m = len(names); Rn = Rm.copy(); np.fill_diagonal(Rn, 0)
strong = [names[i] for i in range(m) if (Rn[i] > 0.5).any()]; weak = [n for n in names if n not in strong]; npairs = int(((Rn > 0.5).sum()) // 2)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.1]})
ax[0].imshow(Rm, cmap="Blues", vmin=0, vmax=1); ax[0].set_xticks(range(m)); ax[0].set_yticks(range(m)); ax[0].set_xticklabels(names, rotation=70, fontsize=6.5, ha="right"); ax[0].set_yticklabels(names, fontsize=6.5)
for i in range(m):
    for j in range(m):
        if i != j and Rn[i, j] > 0.5: ax[0].add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#D97706", lw=1.6))
ax[0].set_title("$|R_s|$, simulated financial file; pairs with $|\\rho^s| > \\tau = 0.5$ outlined", fontsize=8.3)
ax[1].axis("off"); ax[1].set_xlim(0, 8); ax[1].set_ylim(0, 6.4); box(ax[1], 0.2, 5.3, 7.6, 0.9, f"Strong-pair set  $S = \\{{(i, j) : i < j,\\ |\\rho^s_{{ij}}| > \\tau\\}}$\n({npairs} of {m*(m-1)//2} pairs in this file)", fs=8.4)
box(ax[1], 0.2, 1.9, 3.7, 2.8, "", fc="#FFF1DC", ec="#B26A00"); box(ax[1], 4.1, 1.9, 3.7, 2.8, "", fc="#E7F3E8", ec="#2E7D32")
ax[1].text(2.05, 4.45, "Strong attributes (in a pair of $S$):\n$k_j = \\mathrm{round}(0.6\\,k_b)$", ha="center", va="top", fontsize=7.4); ax[1].text(2.05, 3.5, "\n".join(textwrap.wrap(", ".join(strong), 34)), ha="center", va="top", fontsize=6.8)
ax[1].text(5.95, 4.45, "Weak attributes (in no pair of $S$):\n$k_j$ chosen to balance mean $\\log_2 k$", ha="center", va="top", fontsize=7.4); ax[1].text(5.95, 3.5, "\n".join(textwrap.wrap(", ".join(weak), 34)), ha="center", va="top", fontsize=6.8)
arr(ax[1], 3.0, 5.3, 2.05, 4.7); arr(ax[1], 5.0, 5.3, 5.95, 4.7); ax[1].text(0.2, 1.0, "Component C4 of CP-Perm: no ranking and no tertile constraint;\nthe size of the strong set follows the data.", fontsize=7.8, fontstyle="italic"); save(fig, "fig3_3_cpperm.png")
# rank-space block permutation worked example (the study's own routine)
rng = np.random.default_rng(11); x = np.array([31, 18, 47, 25, 52, 12, 39, 44, 21, 36, 29, 58], float); n = len(x); k = 4
a = np.sort(x + rng.normal(0, 1.5, n)).round(1); y, znew = alg2_column(x, k, np.random.default_rng(5), a); z = rank0(x)
fig, ax = plt.subplots(figsize=(11.5, 5.4)); X0 = 3.7; step = 0.72; ax.set_xlim(0, X0 + n * step + 0.3); ax.set_ylim(0, 7.4); ax.axis("off")
rows = [("Record", [str(i + 1) for i in range(n)]), ("Original value $x_i$", [f"{v:.0f}" for v in x]), ("Rank $r_i$ (0 = smallest)", [str(v) for v in z]), ("Rank group (size $k$ = 4)", [str(v // k + 1) for v in z]), ("Permuted rank $r^*_i$", [str(v) for v in znew]), ("Output $y_i = a_{(r^*_i)}$", [f"{v:.1f}" for v in y])]
for ri, (lb, cells) in enumerate(rows):
    yy = 6.0 - ri * 0.95; ax.text(0.05, yy + 0.3, lb, fontsize=8.2, ha="left", va="center", fontweight="bold")
    for ci, c in enumerate(cells): ax.add_patch(Rectangle((X0 + ci * step, yy), step - 0.06, 0.6, fc="#FFF1DC" if ri >= 4 else "#E8EEF7", ec="#2B4C7E", lw=0.8)); ax.text(X0 + ci * step + (step - 0.06) / 2, yy + 0.3, c, ha="center", va="center", fontsize=7.6)
ax.text(0.05, 0.55, "Generated values (sorted):  " + "  ".join(f"{v:.1f}" for v in a) + "\nRanks are permuted only among records whose ranks lie in the same group of $k$ consecutive ranks, so a value can move by at most $k-1$\nrank positions. The output takes the generated value that carries the permuted rank.", fontsize=7.8, va="center")
save(fig, "fig3_4_rank_permutation.png")
# evaluation components
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"width_ratios": [1, 1.1]})
sizes = {"Uniform": [50] * 9, "Ad-k": [30] * 3 + [50] * 3 + [83] * 3, "Random": [83, 30, 50, 50, 30, 83, 50, 83, 30], "Reverse": [83] * 3 + [50] * 3 + [30] * 3}
cols_ = {"Uniform": "#4B5563", "Ad-k": "#2E7D32", "Random": "#B91C1C", "Reverse": "#7E22CE"}
for i, (nm, v) in enumerate(sizes.items()): ax[0].bar(np.arange(9) + (i - 1.5) * 0.2, v, 0.2, color=cols_[nm], label=f"{nm}  (mean log$_2k$ = {np.mean(np.log2(v)):.2f})")
ax[0].set_xticks(range(9)); ax[0].set_xticklabels([f"$X_{{{j+1}}}$" for j in range(9)]); ax[0].set_ylabel("block size $k_j$"); ax[0].set_title("(a) C7: equal-entropy allocations (illustration, $m$ = 9)", fontsize=9.5); ax[0].set_ylim(0, 125); ax[0].legend(frameon=False, fontsize=6.8, ncol=2, loc="upper center")
ax[1].axis("off"); ax[1].set_xlim(0, 10); ax[1].set_ylim(0, 6.4); ax[1].set_title("(b) C8: attack and downstream protocol", fontsize=9.5)
box(ax[1], 0.1, 4.6, 2.5, 1.0, "Dataset, split at\nrandom into halves", fs=7.8); box(ax[1], 3.1, 5.1, 2.4, 0.7, "Member half", fs=8, fc="#DCFCE7", ec="#2E7D32"); box(ax[1], 3.1, 4.0, 2.4, 0.7, "Held-out half", fs=8, fc="#FEE2E2", ec="#B91C1C")
arr(ax[1], 2.6, 5.3, 3.1, 5.45); arr(ax[1], 2.6, 4.9, 3.1, 4.35); box(ax[1], 6.0, 4.9, 3.9, 1.0, "Algorithm 2 on the member half\n→ synthetic table", fs=7.6, fc="#FEF3C7", ec="#B45309"); arr(ax[1], 5.5, 5.45, 6.0, 5.4)
box(ax[1], 0.1, 1.9, 3.1, 1.4, "Membership and linkage\nnearest-record distance;\nAUC and linkage error", fs=7.2, fc="#F3E8FF", ec="#7E22CE"); box(ax[1], 3.4, 1.9, 3.1, 1.4, "Attribute inference\nforest on synthetic QIs;\n$R^2$ on member records", fs=7.2, fc="#F3E8FF", ec="#7E22CE"); box(ax[1], 6.7, 1.9, 3.2, 1.4, "Downstream utility\nforest on synthetic; $R^2$\non held-out real records", fs=7.2, fc="#F3E8FF", ec="#7E22CE")
for xx in (1.65, 4.95, 8.3): arr(ax[1], 7.9, 4.9, xx, 3.3)
ax[1].text(0.1, 0.8, "Each result is a paired comparison across 15 shared seeds.", fontsize=7.6, fontstyle="italic"); save(fig, "fig3_5_evaluation.png")
# ============ Chapter 4 ============
def hm(ax, E, key, title, lim, fmt=0):
    M = np.array([[E[(E.dataset == d) & (E.p == p)][key].iloc[0] for p in PS_] for d in order]); P = np.array([[E[(E.dataset == d) & (E.p == p)][key + "_p"].iloc[0] for p in PS_] for d in order])
    im = ax.imshow(np.clip(M, -lim, lim), cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; t = ("<\u2212100" if v < -100 else f"{v:+.0f}".replace("-", "\u2212")) + ("" if P[i, j] < 0.01 else "\u2020"); ax.text(j, i, t, ha="center", va="center", fontsize=7.2)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{int(p*100)}%" for p in PS_]); ax.set_yticks(range(len(order))); ax.set_yticklabels([L(d) for d in order], fontsize=7.5); ax.set_title(title, fontsize=9); ax.set_xlabel("block size $k_b$ as a share of $n$", fontsize=8); ax.spines[:].set_visible(False)
for name, met, ttl in (("fig4_1_primary.png", "primary", "All-pairs rank error (primary)"), ("fig4_2_strong.png", "strong05", "Strong-pair error, $|\\rho^s| > 0.5$ (exploratory)")):
    E = pd.read_csv(OUT + f"effects_{met}_real.csv"); fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); hm(ax[0], E, "adk", f"Ad-k: {ttl}", 100); hm(ax[1], E, "cp", f"CP-Perm: {ttl}", 100); ax[1].set_ylabel(""); save(fig, name)
T5 = pd.read_csv(OUT + "tstr.csv"); rows = []
for (ds, p), g in T5.groupby(["dataset", "p"]):
    u = g[g.method == "uniform"].sort_values("seed").tstr.values
    from scipy import stats
    r = dict(dataset=ds, p=p)
    for m_ in ("adk", "cp"): v = g[g.method == m_].sort_values("seed").tstr.values; r[m_] = v.mean() - u.mean(); r[m_ + "_p"] = stats.ttest_rel(v, u)[1]
    rows.append(r)
TS = pd.DataFrame(rows); tord = [o for o in order if o in set(TS.dataset)]; fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
for a_, key, ttl in ((ax[0], "adk", "Ad-k"), (ax[1], "cp", "CP-Perm")):
    M = np.array([[TS[(TS.dataset == d) & (TS.p == p)][key].iloc[0] for p in (0.05, 0.10, 0.25)] for d in tord]); P = np.array([[TS[(TS.dataset == d) & (TS.p == p)][key + "_p"].iloc[0] for p in (0.05, 0.10, 0.25)] for d in tord])
    a_.imshow(np.clip(M, -0.1, 0.1), cmap="RdYlGn", vmin=-0.1, vmax=0.1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(3): a_.text(j, i, f"{M[i, j]:+.3f}".replace("-", "\u2212") + ("" if P[i, j] < 0.01 else "\u2020"), ha="center", va="center", fontsize=7.2)
    a_.set_xticks(range(3)); a_.set_xticklabels(["5%", "10%", "25%"]); a_.set_yticks(range(len(tord))); a_.set_yticklabels([L(d) for d in tord], fontsize=7.5); a_.set_title(f"{ttl}: change in downstream $R^2$", fontsize=9); a_.set_xlabel("block size $k_b$ as a share of $n$", fontsize=8); a_.spines[:].set_visible(False)
save(fig, "fig4_3_downstream.png")
Ep = pd.read_csv(OUT + "effects_primary_sim.csv"); Es = pd.read_csv(OUT + "effects_strong05_sim.csv"); fig, ax = plt.subplots(figsize=(8.6, 4.4))
for E, key, c, mk, lb in ((Ep, "adk", "#2E7D32", "o", "Ad-k, all-pairs error (primary)"), (Es, "adk", "#2563EB", "s", "Ad-k, strong-pair error"), (Es, "cp", "#D97706", "^", "CP-Perm, strong-pair error"), (Ep, "rand", "#B91C1C", "x", "Random assignment, all-pairs error")):
    q = E[(E.p == 0.10) & (E.dataset.str.startswith("cluster"))].sort_values("noise"); ax.plot(100 * q.noise, q[key], marker=mk, color=c, label=lb, ls="--" if key == "rand" else "-")
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("share of dependence-free attributes (%)"); ax.set_ylabel("change in error relative to uniform (%)"); ax.legend(frameon=False, fontsize=7.5); save(fig, "fig4_4_designed.png")
cv = pd.read_csv(OUT + "uniform_curve.csv"); fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
for ds, c in (("Simulated financial", "#2563EB"), ("Simulated healthcare", "#059669"), ("CASC (Census)", "#DC2626"), ("Diamonds (3000-row sample)", "#7E22CE")):
    q = cv[cv.dataset == ds].sort_values("k"); ax[0].plot(100 * q.share, q.cpe_rank, "-o", ms=3, color=c, label=L(ds))
ax[0].set_xscale("log"); ax[0].set_xlabel("uniform block size $k$ as a share of $n$ (%)"); ax[0].set_ylabel("all-pairs rank error"); ax[0].set_title("(a) Error rises faster than $\\log_2 k$", fontsize=9.5); ax[0].legend(frameon=False, fontsize=7.5)
cn = N["cnt"]; labs = ["Ad-k", "CP-Perm", "Random", "Reverse"]; w = 0.35
for i, (met, nm) in enumerate((("primary", "all-pairs error (primary)"), ("strong05", "strong-pair error (exploratory)"))):
    c = cn[met]["real"]; vals = [c["med_adk"], c["med_cp"], c["med_rand"], c["med_rev"]]; ax[1].bar(np.arange(4) + (i - 0.5) * w, vals, w, label=nm, color=["#2E7D32", "#2563EB"][i])
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs); ax[1].set_ylabel("median change vs uniform (%)"); ax[1].set_title("(b) Informed and uninformed allocations", fontsize=9.5); ax[1].legend(frameon=False, fontsize=7.5); save(fig, "fig4_5_penalty.png")
att = N["att"]; ds_ = [d for d in order if d in att]; fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0)); x_ = np.arange(len(ds_))
for a_, key, pk, ttl in ((ax[0], "d_r2", "p_r2", "Attribute-inference $R^2$"), (ax[1], "d_auc", "p_auc", "Record-level membership AUC")):
    v = [att[d][key] for d in ds_]; cc = ["#2E7D32" if att[d][pk] < 0.01 else "#9CA3AF" for d in ds_]; a_.bar(x_, v, color=cc); a_.axhline(0, color="k", lw=0.8); a_.set_xticks(x_); a_.set_xticklabels([L(d) for d in ds_], rotation=30, ha="right", fontsize=7.5); a_.set_title(f"{ttl}: Ad-k minus uniform", fontsize=9)
ax[0].set_ylabel("change (negative = less leakage)"); save(fig, "fig4_6_attacks.png"); print("figures done")
