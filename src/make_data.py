import os
import numpy as np, pandas as pd, json, sys, warnings
from scipy import stats
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
from perm import spearman_corr
OUT = "out/"; U = "\u2212"
def f(x, d=1, sign=True):
    s = f"{abs(x):.{d}f}"; neg = x < 0 and float(s) != 0; return (U if neg else ("+" if sign and float(s) != 0 else "")) + s
def cell(g, p): return f(g, 1) + ("" if p < 0.01 else "\u2020")
SHORT = {"Diamonds (3000-row sample)": "Diamonds (sample)", "CASC (Census)": "CASC (Census)"}
sh = lambda s: SHORT.get(s, s)
D = pd.read_csv(OUT + "rank_datasets.csv"); S = pd.read_csv(OUT + "rank_sim.csv"); T5 = pd.read_csv(OUT + "tstr.csv"); A = pd.read_csv(OUT + "attacks_faithful.csv")
for d in (D, S): d["um_loss"] = 1 - d.um
def effects(df, metric, hi=0.6):
    rows = []
    for (ds, p), g in df.groupby(["dataset", "p"]):
        g = g[(g.hi == hi) | (g.method == "uniform")]; b = g[g.method == "uniform"].sort_values("seed")[metric].values
        if np.isnan(b).any(): continue
        def eff(sub): return 100 * (b.mean() - sub.mean()) / b.mean(), float(stats.ttest_rel(b, sub)[1]), float((b - sub).mean() / (b - sub).std(ddof=1))
        a = g[g.method == "adk"].sort_values("seed")[metric].values; c = g[g.method == "cp"].sort_values("seed")[metric].values; v = g[g.method == "reverse"].sort_values("seed")[metric].values
        r = g[g.method == "random"].groupby("seed")[metric].mean().sort_index().values
        ea, ec = eff(a), eff(c); row = dict(dataset=ds, p=p, noise=float(g.noise.iloc[0]), uni=float(b.mean()), adk=ea[0], adk_p=ea[1], adk_dz=ea[2], cp=ec[0], cp_p=ec[1], rand=100 * (b.mean() - r.mean()) / b.mean(), rev=100 * (b.mean() - v.mean()) / b.mean())
        d = r - a; row["adk_vs_rand"] = 100 * (r.mean() - a.mean()) / r.mean(); row["adk_vs_rand_p"] = float(stats.ttest_rel(r, a)[1]); rows.append(row)
    return pd.DataFrame(rows)
def counts(E):
    sa = E.adk_p < 0.01; sc = E.cp_p < 0.01
    return dict(n=len(E), adk_better=int(((E.adk > 0) & sa).sum()), adk_worse=int(((E.adk < 0) & sa).sum()), cp_better=int(((E.cp > 0) & sc).sum()), cp_worse=int(((E.cp < 0) & sc).sum()), adk_beats_rand=int((E.adk_vs_rand > 0).sum()), mean_adk=float(E.adk.mean()), mean_cp=float(E.cp.mean()), mean_rand=float(E.rand.mean()), mean_rev=float(E.rev.mean()), med_adk=float(E.adk.median()), med_cp=float(E.cp.median()), med_rand=float(E.rand.median()), med_rev=float(E.rev.median()))
MET = {"primary": "cpe_rank", "strong05": "sig05", "signal03": "sig03", "um": "um_loss"}
EF = {k: (effects(D, m), effects(S, m)) for k, m in MET.items()}
order = ["Auto MPG", "Breast cancer", "Diabetes", "Wine", "CASC (Census)", "Artificial (paper)", "Simulated healthcare", "Diamonds (3000-row sample)", "Simulated financial"]
dens = json.load(open(OUT + "dataset_density.json")); Xs, cols = load_datasets()
N = {}; T = {}; PS_ = [0.02, 0.05, 0.10, 0.25]
# ---------- tables
def wide(E, keys):
    rows = []
    for ds in order:
        q = E[E.dataset == ds].set_index("p"); rows.append([sh(ds), f"{100*q.noise.iloc[0]:.0f}%"] + [cell(q.loc[p, k], q.loc[p, k + "_p"]) for k in keys for p in PS_])
    return rows
for key in ("primary", "strong05", "signal03", "um"): T[key] = wide(EF[key][0], ["adk", "cp"])
cnt = {k: (counts(EF[k][0]), counts(EF[k][1])) for k in MET}
N["cnt"] = {k: dict(real=v[0], sim=v[1]) for k, v in cnt.items()}
# datasets table
T["datasets"] = []
for ds in order:
    X = Xs[ds]; C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0); m = X.shape[1]; iu = np.triu_indices(m, 1)
    T["datasets"].append([sh(ds), str(X.shape[0]), str(m), f"{100*(C[iu] > 0.5).mean():.0f}%", f"{100*(C.max(1) < 0.3).mean():.0f}% ({int((C.max(1) < 0.3).sum())} of {m})", f"{np.median(C[iu]):.2f}"])
# summary counts table
def crow(lab, k): c = cnt[k][0]; return [lab, f"{c['adk_better']} / {c['adk_worse']}", f"{c['cp_better']} / {c['cp_worse']}", f"{c['adk_beats_rand']} of {c['n']}", f"{f(c['med_adk'])}%", f"{f(c['med_cp'])}%", f"{f(c['med_rand'])}%"]
T["counts"] = [crow("All-pairs rank error (primary)", "primary"), crow("1 \u2212 UM (paper's metric)", "um"), crow("Pairs with |\u03c1| > 0.3 (exploratory)", "signal03"), crow("Pairs with |\u03c1| > 0.5 (exploratory)", "strong05")]
# downstream
rows = []; ts = []
for (ds, p), g in T5.groupby(["dataset", "p"]):
    u = g[g.method == "uniform"].sort_values("seed").tstr.values; r = dict(dataset=ds, p=p, uni=float(u.mean()))
    for m in ("adk", "cp", "random", "reverse"): v = g[g.method == m].sort_values("seed").tstr.values; r[m] = float(v.mean() - u.mean()); r[m + "_p"] = float(stats.ttest_rel(v, u)[1])
    ts.append(r)
TS = pd.DataFrame(ts); T["tstr"] = []
tord = [o for o in order if o in set(TS.dataset)]
for ds in tord:
    q = TS[TS.dataset == ds].set_index("p"); row = [sh(ds)]
    for p in (0.05, 0.10, 0.25): row += [f"{q.loc[p, 'uni']:.3f}", f(q.loc[p, "adk"], 3) + ("" if q.loc[p, "adk_p"] < 0.01 else "\u2020"), f(q.loc[p, "cp"], 3) + ("" if q.loc[p, "cp_p"] < 0.01 else "\u2020")]
    T["tstr"].append(row)
sg = TS.adk_p < 0.01; sc_ = TS.cp_p < 0.01
N["tstr"] = dict(n=len(TS), adk_better=int(((TS.adk > 0) & sg).sum()), adk_worse=int(((TS.adk < 0) & sg).sum()), cp_better=int(((TS.cp > 0) & sc_).sum()), cp_worse=int(((TS.cp < 0) & sc_).sum()), adk_beats_rand=int((TS.adk > TS.random).sum()),
                 adk_min=float(TS.adk.min()), adk_max=float(TS.adk.max()), adk_max_row=TS.loc[TS.adk.idxmax(), ["dataset", "p"]].tolist(), adk_min_row=TS.loc[TS.adk.idxmin(), ["dataset", "p"]].tolist())
real_only = TS[TS.dataset.isin(["CASC (Census)", "Diamonds (3000-row sample)", "Breast cancer", "Auto MPG", "Diabetes"])]
N["tstr"]["real_min"] = float(real_only.adk.min()); N["tstr"]["real_max"] = float(real_only.adk.max())
# attacks
S6 = A[A["mode"] == "sampled"]; Cm = A[A["mode"] == "cm3"]; T["attacks"] = []; att = {}
for ds in order:
    g = S6[S6.dataset == ds]
    if g.empty: continue
    u = g[g.method == "uniform"].sort_values("seed"); a = g[g.method == "adk"].sort_values("seed"); c = Cm[Cm.dataset == ds]; cu = c[c.method == "uniform"]; ca = c[c.method == "adk"]
    d_r2 = a.r2.mean() - u.r2.mean(); p_r2 = stats.ttest_rel(a.r2, u.r2)[1]; d_auc = a.mia.mean() - u.mia.mean(); p_auc = stats.ttest_rel(a.mia, u.mia)[1]
    att[ds] = dict(r2_u=u.r2.mean(), d_r2=d_r2, p_r2=p_r2, auc_u=u.mia.mean(), d_auc=d_auc, p_auc=p_auc, cm3_u=cu.cm3.mean(), cm3_a=ca.cm3.mean(), u_u=cu.u.mean(), u_a=ca.u.mean())
    T["attacks"].append([sh(ds), f"{u.r2.mean():.3f}", f(d_r2, 3) + ("" if p_r2 < 0.01 else "\u2020"), f"{u.mia.mean():.3f}", f(d_auc, 3) + ("" if p_auc < 0.01 else "\u2020"), f"{cu.cm3.mean():.4f} / {ca.cm3.mean():.4f}", f"{cu.u.mean():.4f} / {ca.u.mean():.4f}"])
N["att"] = att
V = A[A["mode"].isin(["sampled", "original"]) & (A.method == "uniform")].groupby(["dataset", "mode"]).vmia.mean().unstack("mode")
T["vmia"] = [[sh(ds), f"{V.loc[ds, 'sampled']:.3f}", f"{V.loc[ds, 'original']:.3f}"] for ds in order if ds in V.index]
N["vmia_sampled_min"] = f"{V.sampled.min():.3f}"; N["vmia_sampled_max"] = f"{V.sampled.max():.3f}"; N["vmia_orig_min"] = f"{V.original.min():.3f}"; N["vmia_orig_max"] = f"{V.original.max():.3f}"
N["att_better"] = int(sum(1 for v in att.values() if v["d_r2"] < 0 and v["p_r2"] < 0.01)); N["att_n"] = len(att); N["cm3_lower"] = int(sum(1 for v in att.values() if v["cm3_a"] < v["cm3_u"])); N["att_auc_lower"] = int(sum(1 for v in att.values() if v["d_auc"] < 0 and v["p_auc"] < 0.01))
N["r2_u_min"] = f"{min(v['r2_u'] for v in att.values()):.2f}"; N["r2_u_max"] = f"{max(v['r2_u'] for v in att.values()):.2f}"; N["auc_u_min"] = f"{min(v['auc_u'] for v in att.values()):.2f}"; N["auc_u_max"] = f"{max(v['auc_u'] for v in att.values()):.2f}"
# designed tables
Es_p, Es_s = EF["primary"][1], EF["strong05"][1]; T["designed"] = []
dord = [f"cluster c={c}" for c in (2, 3, 4, 6, 8, 10, 12)] + ["equicorrelated rho=0.3", "equicorrelated rho=0.6"]
for ds in dord:
    a = Es_p[(Es_p.dataset == ds) & (Es_p.p == 0.10)].iloc[0]; b = Es_s[(Es_s.dataset == ds) & (Es_s.p == 0.10)]
    b = b.iloc[0] if len(b) else None; nz = float(a.noise)
    T["designed"].append([ds.replace("cluster c=", "Cluster of ").replace("equicorrelated rho=", "Equicorrelated, \u03c1 = ") + (" of 12" if ds.startswith("cluster") else ""), f"{100*nz:.0f}%", cell(a.adk, a.adk_p), cell(a.rand, 1.0)] + ([cell(b.adk, b.adk_p), cell(b.cp, b.cp_p), cell(b.rand, 1.0)] if b is not None else ["n/a", "n/a", "n/a"]))
# gate
G = {}
for k in MET:
    E = pd.concat([EF[k][0], EF[k][1]]); use = E.noise >= 0.2; adk = E.adk.where(use, 0.0); pv = E.adk_p.where(use, 1.0)
    G[k] = dict(n=len(E), used=int(use.sum()), better=int(((adk > 0) & (pv < 0.01)).sum()), worse=int(((adk < 0) & (pv < 0.01)).sum()), mean_gated=float(E.adk[use].median()), mean_always=float(E.adk.median()), always_better=int(((E.adk > 0) & (E.adk_p < 0.01)).sum()), always_worse=int(((E.adk < 0) & (E.adk_p < 0.01)).sum()))
N["gate"] = G; T["gate"] = [[lab, f"{G[k]['always_better']} / {G[k]['always_worse']}", f"{f(G[k]['mean_always'])}%", f"{G[k]['better']} / {G[k]['worse']}", f"{f(G[k]['mean_gated'])}%"] for lab, k in [("All-pairs rank error (primary)", "primary"), ("1 \u2212 UM", "um"), ("Pairs with |\u03c1| > 0.3", "signal03"), ("Pairs with |\u03c1| > 0.5", "strong05")]]
# noise-share relation, p split, spread sensitivity
E5 = EF["strong05"][0]; r_, p_ = stats.spearmanr(E5.noise, E5.adk); N["rho_noise_strong"] = f"{r_:.2f}"; N["rho_noise_strong_p"] = f"{p_:.3f}"
E1 = EF["primary"][0]; r2_, p2_ = stats.spearmanr(E1.noise, E1.adk); N["rho_noise_primary"] = f"{r2_:.2f}"; N["rho_noise_primary_p"] = f"{p2_:.2f}"
N["split_strong"] = {str(p): dict(better=int(((g.adk > 0) & (g.adk_p < .01)).sum()), worse=int(((g.adk < 0) & (g.adk_p < .01)).sum())) for p, g in E5.groupby("p")}
N["split_primary"] = {str(p): dict(better=int(((g.adk > 0) & (g.adk_p < .01)).sum()), worse=int(((g.adk < 0) & (g.adk_p < .01)).sum())) for p, g in E1.groupby("p")}
N["spread75"] = {k: counts(effects(D, m, 0.75)) for k, m in MET.items()}
# per-dataset ranges (strong pair), used in prose
rng_ = {}
for ds in order:
    q = E5[E5.dataset == ds]; qc = q; rng_[ds] = dict(adk_min=float(q.adk.min()), adk_max=float(q.adk.max()), cp_min=float(q.cp.min()), cp_max=float(q.cp.max()))
N["rng_strong"] = rng_
rng2 = {}
for ds in order:
    q = E1[E1.dataset == ds]; rng2[ds] = dict(adk_min=float(q.adk.min()), adk_max=float(q.adk.max()), cp_min=float(q.cp.min()), cp_max=float(q.cp.max()), uni=float(q.uni.mean()))
N["rng_primary"] = rng2
for k, (a_, b_) in EF.items(): a_.assign(set='real').to_csv(OUT + f'effects_{k}_real.csv', index=False); b_.assign(set='sim').to_csv(OUT + f'effects_{k}_sim.csv', index=False)
# trade-off curve, floor
cv = pd.read_csv(OUT + "uniform_curve.csv"); fl = cv[cv.k == cv.n].set_index("dataset"); N["floor"] = {d: float(fl.loc[d, "cpe_rank"]) for d in fl.index}
# runtime
rt = pd.read_csv(OUT + "runtime.csv"); T["runtime"] = [[sh(r.dataset), f"{r.n}", f"{r.m}", f"{r.uniform_ms:.1f}", f"{r.adk_overhead_pct:.1f}", f"{r.cp_overhead_pct:.1f}"] for r in rt.itertuples()]
N["rt"] = dict(adk_min=float(rt.adk_overhead_pct.min()), adk_max=float(rt.adk_overhead_pct.max()), cp_min=float(rt.cp_overhead_pct.min()), cp_max=float(rt.cp_overhead_pct.max()), ms_max=float(max(rt.uniform_ms.max(), (rt.uniform_ms * (1 + rt.adk_overhead_pct / 100)).max())))
# validation, allocation examples, determinism
val = json.load(open(OUT + "validation.json")); T["validation"] = [[r["method"], f"{r['U']:.5f} / {r['U_paper']:.5f}", f"{r['UM']:.5f} / {r['UM_paper']:.5f}", f"{r['CM3']:.5f} / {r['CM3_paper']:.5f}"] for r in val["table"]]; N["val"] = val
N["det"] = json.load(open(OUT + "determinism.json")) if __import__("os").path.exists(OUT + "determinism.json") else {}
ex = json.load(open(OUT + "allocation_examples.json")); N["ex"] = ex
for nm, key in (("CASC (Census)", "alloc_casc"), ("Simulated financial", "alloc_fin")):
    T[key] = [[r["attribute"], f"{r['centrality']:.2f}", f"{r['max_rho']:.2f}", str(r["adk_k"]), str(r["cp_k"])] for r in ex[nm]["rows"]]; N[key + "_kb"] = ex[nm]["kb"]
# original-values variant and entropy equality
Do = pd.read_csv(OUT + "rank_datasets_original.csv"); Do["um_loss"] = 1 - Do.um
N["orig"] = {k: counts(effects(Do, m)) for k, m in MET.items()}
H0 = {}
for nm, df in (("sampled", D), ("original", Do)):
    q = df[df.method != "uniform"].copy(); q["dH"] = (q.H - np.log2(q.kb)).abs(); H0[nm] = {m_: float(q[q.method == m_].dH.max()) for m_ in ("adk", "cp", "random", "reverse")}
    H0[nm]["cp_median"] = float(q[q.method == "cp"].dH.median()); H0[nm]["cp_n_over_0p02"] = int((q[q.method == "cp"].groupby(["dataset", "p"]).dH.first() > 0.02).sum()); H0[nm]["cp_n"] = int(q[q.method == "cp"].groupby(["dataset", "p"]).ngroups)
N["Hdiff"] = H0
# counts for random/reverse across datasets
N["n_real"] = len(EF["primary"][0]); N["n_sim"] = len(EF["primary"][1])
json.dump(dict(N=N, T=T, L={}), open("out/data_new.json", "w"), indent=1, default=float)
print("tables:", list(T)); print(json.dumps({k: N["cnt"][k]["real"] for k in N["cnt"]}, indent=0, default=float)[:1800])
print("gate:", json.dumps(N["gate"], default=float)[:900]); print("noise rho strong:", N["rho_noise_strong"], N["rho_noise_strong_p"], "| primary:", N["rho_noise_primary"], N["rho_noise_primary_p"])
print("tstr:", N["tstr"]); print("attacks better/n:", N["att_better"], N["att_n"], "cm3 lower:", N["cm3_lower"], "auc lower:", N["att_auc_lower"]); print("runtime:", N["rt"]); print("det:", N["det"])
