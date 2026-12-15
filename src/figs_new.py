import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
N = json.load(open("out/final_numbers.json")); OUT = "out/figs/"
names = {"adk": "Ad-k, tertile form", "F0": "Ad-k, final form", "cp": "CP-Perm, original", "CPF70": "CP-Perm, derived (floor 0.7)"}; order = ["adk", "F0", "cp", "CPF70"]
G, Nd, R = "#3B8B5A", "#C9CED6", "#C0504D"
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
for ax, grp, ttl in ((axs[0], "ALL", "(a) All 105 held-out settings"), (axs[1], "confirm_real", "(b) The 15 real-table settings")):
    for i, m in enumerate(order[::-1]):
        d = N["confirm"][f"{m}|{grp}"]; n = d["n"]; b, w = d["better"], d["worse"]; nd = n - b - w
        ax.barh(i, b, color=G, edgecolor="white"); ax.barh(i, nd, left=b, color=Nd, edgecolor="white"); ax.barh(i, w, left=b + nd, color=R, edgecolor="white")
        ax.text(b / 2, i, str(b) if b >= 3 else "", ha="center", va="center", color="white", fontsize=8, fontweight="bold"); ax.text(b + nd + w / 2, i, str(w) if w >= 3 else "", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if 0 < w < 3: ax.text(n + 0.5, i, f"{w} worse", va="center", fontsize=7, color=R)
    ax.set_yticks(range(4)); ax.set_yticklabels([names[m] for m in order[::-1]]); ax.set_xlabel("settings"); ax.set_title(ttl, fontsize=9, loc="left")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=G, label="significantly better than uniform"), Patch(color=Nd, label="not different"), Patch(color=R, label="significantly worse")], loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(); fig.savefig(OUT + "fig4_1_confirmation.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
# privacy figure
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3)); P = N["pooled_privacy"]; meas = [("attr_inf", "Attribute inference R²", 1, 0.03), ("mia", "Membership AUC", 1, 0.02), ("link", "Linkage error (sign reversed)", -1, 0.03)]; ax = axs[0]
cols = {"adk": "#7A8FA6", "F0": "#1F4E79"}; ypos = np.arange(3)[::-1]
for off, m in ((0.12, "adk"), (-0.12, "F0")):
    mean = [P[m][k]["mean"] * s for k, _, s, _ in meas]; bound = [P[m][k]["bound"] * s if s > 0 else -P[m][k]["bound"] for k, _, s, _ in meas]
    ax.errorbar(mean, ypos + off, xerr=[np.maximum(np.array(bound) - np.array(mean), 0) * 0, np.maximum(np.array(bound) - np.array(mean), 0)], fmt="o", color=cols[m], capsize=3, label=names[m], ms=5)
for y, (_, _, _, mar) in zip(ypos, meas): ax.plot([mar, mar], [y - 0.3, y + 0.3], color="#C0504D", lw=1.6)
ax.axvline(0, color="#555", lw=0.8); ax.set_yticks(ypos); ax.set_yticklabels([m[1] for m in meas]); ax.set_xlabel("mean change in attacker success vs uniform\n(positive = worse; red tick = margin; bar = 95% bound)", fontsize=8); ax.set_title("(a) Attack risk, pooled over 105 settings", fontsize=9, loc="left"); ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2)
ax = axs[1]; x = np.arange(4); w = 0.36; v1 = [N["confirm"][f"{m}|ALL"]["priv"] for m in order]; v2 = [N["confirm"][f"{m}|ALL"]["cm3"] for m in order]
ax.bar(x - w / 2, v1, w, color="#1F4E79", label="attack risk non-inferior (all 3)"); ax.bar(x + w / 2, v2, w, color="#B07D2B", label="CM3 non-inferior (margin 10%)")
for xi, a, b in zip(x, v1, v2): ax.text(xi - w / 2, a + 1, str(a), ha="center", fontsize=8); ax.text(xi + w / 2, b + 1, str(b), ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["Ad-k\ntertile", "Ad-k\nfinal", "CP-Perm\noriginal", "CP-Perm\nderived"], fontsize=8); ax.set_ylabel("settings (of 105)"); ax.set_ylim(0, 112); ax.set_title("(b) Settings meeting each privacy criterion", fontsize=9, loc="left"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "fig4_3_privacy.png", dpi=200, bbox_inches="tight", facecolor="white"); print("figs ok")
