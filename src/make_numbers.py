import pandas as pd, numpy as np, json
from scipy import stats
N = {}
def grp_summary(S, methods, groups):
    out = {}
    for meth in methods:
        for g in groups:
            q = S[(S.method == meth) & ((S.group == g) | (g == "ALL"))] if g != "ALL" else S[S.method == meth]
            if g == "ALL" and "group" in S: q = S[S.method == meth]
            o = dict(n=int(len(q)), better=int(q.u1_better.sum()), worse=int(q.u1_worse.sum()), median=float(q.u1_ch.median()), priv=int(q.priv_ni.sum()), both=int(q.success.sum()), cm3=int(q.cm3_ni.fillna(False).sum()), cm3n=int(q.cm3_ni.notna().sum()), kmin=float(q.kmin_ratio.mean()), dH=float(q.dH.mean()))
            if "u2_better" in q: o.update(u2b=int(q.u2_better.sum()), u2w=int(q.u2_worse.sum()))
            out[f"{meth}|{g}"] = o
    return out
d2 = pd.read_csv("out/final2_design_summary.csv"); d3 = pd.read_csv("out/final3_design_summary.csv")
N["design"] = {**grp_summary(d2, ["adk", "F0", "F70", "F85"], ["design_dev", "design_sim", "ALL"]), **grp_summary(d3, ["cp", "CPF0", "CPF70"], ["design_dev", "design_sim", "ALL"])}
c2 = pd.read_csv("out/final2_confirm_summary.csv"); c3 = pd.read_csv("out/final3_confirm_summary.csv")
N["confirm"] = {**grp_summary(c2, ["adk", "F0"], ["confirm_real", "confirm_sim", "ALL"]), **grp_summary(c3, ["cp", "CPF70"], ["confirm_real", "confirm_sim", "ALL"])}
# secondary metrics (all-pairs, strong-pair) on the confirmation set, raw paired tests
raw = pd.concat([pd.read_csv("out/final2_confirm.csv"), pd.read_csv("out/final3_confirm.csv")[lambda d: d.method != "uniform"]]); sec = {}
for meth in ["adk", "F0", "cp", "CPF70"]:
    for col in ["allpairs", "strong"]:
        ch = []; sg = []
        for (g, ds, p), gg in raw.groupby(["group", "dataset", "p"]):
            u = gg[gg.method == "uniform"].sort_values("seed")[col].values; c = gg[gg.method == meth].sort_values("seed")[col].values; ok = ~(np.isnan(u) | np.isnan(c)); u, c = u[ok], c[ok]
            if len(u) < 3: continue
            same = np.allclose(u, c); ch.append(0.0 if same else 100 * (u.mean() - c.mean()) / abs(u.mean())); sg.append(1.0 if same else stats.ttest_rel(u, c)[1])
        ch, sg = np.array(ch), np.array(sg); sec[f"{meth}|{col}"] = dict(n=len(ch), better=int(((sg < .01) & (ch > 0)).sum()), worse=int(((sg < .01) & (ch < 0)).sum()), median=float(np.median(ch)))
N["secondary"] = sec
# per real table, final forms
rt = {}
for ds, g in c2[(c2.group == "confirm_real")].groupby("dataset"):
    row = {}
    for meth, S in (("adk", c2), ("F0", c2), ("cp", c3), ("CPF70", c3)):
        q = S[(S.group == "confirm_real") & (S.dataset == ds) & (S.method == meth)]; row[meth] = dict(better=int(q.u1_better.sum()), worse=int(q.u1_worse.sum()), median=float(q.u1_ch.median()))
    rt[ds] = row
N["real_tables"] = rt
# pooled non-inferiority (setting-level mean differences; one-sided 95% bound across settings)
pooled = {}
for meth, S in (("adk", c2), ("F0", c2), ("cp", c3), ("CPF70", c3)):
    q = S[S.method == meth]; r = {}
    for col, mar, sgn in (("attr_inf", 0.03, 1), ("mia", 0.02, 1), ("link", 0.03, -1)):
        d = q[col + "_diff"].values; mean = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.95, len(d) - 1); bound = mean + t * se if sgn > 0 else mean - t * se
        r[col] = dict(mean=float(mean), bound=float(bound), margin=mar, ok=bool(bound <= mar if sgn > 0 else bound >= -mar), settings_ni=int(q[col + "_ni"].sum()), n=int(len(q)))
    pooled[meth] = r
N["pooled_privacy"] = pooled
# sign tests
N["sign"] = {m: float(stats.binomtest(int(N["confirm"][f"{m}|ALL"]["better"]), int(N["confirm"][f"{m}|ALL"]["better"] + N["confirm"][f"{m}|ALL"]["worse"]), 0.5).pvalue) for m in ["adk", "F0", "cp", "CPF70"]}
# real-table structure
N["real_share"] = {"California housing": 0.0, "NYC taxi trips": 0.17, "Titanic": 0.0, "Gapminder": 0.40, "Exoplanets": 0.20}
json.dump(N, open("out/final_numbers.json", "w"), indent=1); print(json.dumps({k: N[k] for k in ("confirm", "sign")}, indent=0)[:2500]); print(json.dumps(N["pooled_privacy"]["F0"]), "\n", json.dumps(N["secondary"]))
