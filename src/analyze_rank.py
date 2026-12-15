import numpy as np, pandas as pd, json
from scipy import stats
OUT = "out/"
def paired(a, b):
    d = a - b; t, p = stats.ttest_rel(a, b); return 100 * d.mean() / a.mean(), float(p)
def table(df, metric):
    rows = []
    for (ds, p), g in df.groupby(["dataset", "p"]):
        g = g[(g.hi == 0.6) | (g.method == "uniform")]; b = g[g.method == "uniform"].sort_values("seed")[metric].values
        if np.isnan(b).any(): continue
        a = g[g.method == "adk"].sort_values("seed")[metric].values; r = g[g.method == "random"].groupby("seed")[metric].mean().sort_index().values; v = g[g.method == "reverse"].sort_values("seed")[metric].values
        c = g[g.method == "cp"].sort_values("seed")[metric].values
        gain, pv = paired(b, a); rows.append(dict(dataset=ds, p=p, noise=g.noise.iloc[0], adk=gain, pv=pv, rand=100 * (b.mean() - r.mean()) / b.mean(), rev=100 * (b.mean() - v.mean()) / b.mean(), cp=paired(b, c)[0], cp_p=paired(b, c)[1], adk_vs_rand=paired(r, a)[0]))
    return pd.DataFrame(rows)
def count(T): s = T.pv < 0.01; return f"better {int(((T.adk>0)&s).sum())}, worse {int(((T.adk<0)&s).sum())} of {len(T)}; beats random assignment {int((T.adk_vs_rand>0).sum())}/{len(T)}; CP-Perm better {int(((T.cp>0)&(T.cp_p<0.01)).sum())}"
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    Dd = pd.read_csv(OUT + "rank_datasets.csv"); Ss = pd.read_csv(OUT + "rank_sim.csv")
    for metric, label in (("cpe_rank", "ALL-PAIRS rank-correlation error"), ("sig03", "SIGNAL error, pairs with |rho_s|>0.3"), ("sig05", "STRONG-pair error, |rho_s|>0.5 (the thesis tau)"), ("um", "1-UM (paper's metric)")):
        D = Dd.copy(); S = Ss.copy()
        if metric == "um": D["um"] = 1 - D.um; S["um"] = 1 - S.um
        TD = table(D, metric); TS = table(S, metric)
        print(f"\n##### {label}\n datasets: {count(TD)}\n designed: {count(TS)}")
        for gate in (0.2,):
            G = pd.concat([TD, TS]); use = G.noise >= gate; adk = G.adk.where(use, 0.0); pv = G.pv.where(use, 1.0)
            print(f" GATED Ad-k (>= {gate:.0%} dependence-free attributes): better {int(((adk>0)&(pv<.01)).sum())}, worse {int(((adk<0)&(pv<.01)).sum())} of {len(G)} settings; mean gain {adk.mean():+.1f}% (always-on {G.adk.mean():+.1f}%)")
        if metric in ("sig05",):
            print(TD.sort_values(["noise", "p"])[["dataset", "noise", "p", "adk", "pv", "rand", "rev", "cp"]].round(2).to_string(index=False))
    TD = table(Dd, "sig05"); print("\nSpearman(noise share, Ad-k gain on strong pairs) over dataset-settings:", np.round(stats.spearmanr(TD.noise, TD.adk), 3))
    print("by block-size share p:", {p: (int(((g.adk>0)&(g.pv<.01)).sum()), int(((g.adk<0)&(g.pv<.01)).sum())) for p, g in TD.groupby("p")}, "(better, worse)")
