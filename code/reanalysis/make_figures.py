#!/usr/bin/env python3
"""Figures 1 and 2 of the manuscript.

Figure 1  Task-dependent association between video-derived kinematics and contralateral putaminal DaT binding
          (Dataset 1, OFF medication).
Figure 2  Therapy response by kinematic domain (Datasets 2 and 3), feature-level summaries across cohorts,
          and OFF-ON change within Dataset 1.

Usage   python3 make_figures.py <repository root> <output dir>
Reads   data/final_merged_data.csv
        data/aggregated/{clusterrobust_vs_pooled_bivariate,fig1B_pd_concordance}.csv
        data/intervention_cohorts/{medication_*_hand_opening,all_patients_*_Bilateral_Average}.csv
        manuscript_numbers.csv and state_axis_feature_level.csv (next to this script)
Writes  Figure_1.{pdf,png}, Figure_2.{pdf,png} to <output dir>; figures_source_data.csv next to this script

Every composite estimate that is plotted is recomputed here and compared with manuscript_numbers.csv; the script
stops if they differ.
"""
import warnings; warnings.filterwarnings("ignore")
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, t as tdist

ROOT, OUT = sys.argv[1], sys.argv[2]
DPI = int(sys.argv[3]) if len(sys.argv) > 3 else 600
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(OUT, exist_ok=True)
DATA = ROOT + "/data"; CA = ROOT + "/data/intervention_cohorts"
PID, DAT = "Patient ID", "Contralateral_Putamen_Z"
NUM = pd.read_csv(HERE + "/manuscript_numbers.csv").set_index(["section", "quantity"])
FEAT = pd.read_csv(HERE + "/state_axis_feature_level.csv", index_col=0)
SRC = []                                                    # source data of every plotted value

# ---------------------------------------------------------------- style
INK, INK2, GRID = "#191919", "#666666", "#e2e2e2"
COL = {"Variability": "#D55E00", "Speed": "#009E73", "Amplitude": "#0072B2"}   # all-pairs CVD dE >= 11, contrast >= 3:1 on white
MRK = {"Variability": "^", "Speed": "s", "Amplitude": "o"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})

SETS = {"variability_CV": ["cvamplitude", "cvspeed", "cvrmsvelocity", "cvopeningspeed", "cvclosingspeed"],
        "variability_SD": ["stdamplitude", "stdspeed", "stdrmsvelocity", "stdopeningspeed", "stdclosingspeed"],
        "speed": ["meanspeed", "meanrmsvelocity", "meanopeningspeed", "meanclosingspeed", "rate"],
        "amplitude": ["meanamplitude"]}
SGN = {"variability_CV": 1, "variability_SD": 1, "speed": -1, "amplitude": -1}          # orientation: higher = worse
CLAB = {"variability_CV": "Variability (CV)", "variability_SD": "Variability (SD)", "speed": "Speed", "amplitude": "Amplitude"}
CDOM = {"variability_CV": "Variability", "variability_SD": "Variability", "speed": "Speed", "amplitude": "Amplitude"}
IN_COMPOSITE = set(sum(SETS.values(), []))
NAME = {"cvamplitude": "Amplitude CV", "cvspeed": "Speed CV", "cvrmsvelocity": "RMS velocity CV", "cvopeningspeed": "Opening speed CV",
        "cvclosingspeed": "Closing speed CV", "stdamplitude": "Amplitude SD", "stdspeed": "Speed SD", "stdrmsvelocity": "RMS velocity SD",
        "stdopeningspeed": "Opening speed SD", "stdclosingspeed": "Closing speed SD", "cvcycleduration": "Cycle duration CV",
        "stdcycleduration": "Cycle duration SD", "rangecycleduration": "Cycle duration range", "amplitudedecay": "Amplitude decay",
        "velocitydecay": "Velocity decay", "ratedecay": "Rate decay", "meanspeed": "Mean speed", "meanrmsvelocity": "Mean RMS velocity",
        "meanopeningspeed": "Mean opening speed", "meanclosingspeed": "Mean closing speed", "rate": "Rate",
        "meancycleduration": "Mean cycle duration", "meanamplitude": "Mean amplitude"}
BLOCKS = [("Variability: CV", SETS["variability_CV"]), ("Variability: SD", SETS["variability_SD"]),
          ("Variability: timing, decrement", ["cvcycleduration", "stdcycleduration", "rangecycleduration", "amplitudedecay", "velocitydecay", "ratedecay"]),
          ("Speed", SETS["speed"] + ["meancycleduration"]), ("Amplitude", ["meanamplitude"])]


def domain(f):                                              # three-domain taxonomy used for the feature counts in the text
    f = f.lower()
    if any(k in f for k in ("cv", "std", "range", "decay")): return "Variability"
    return "Amplitude" if "amplitude" in f else "Speed"


def z(s): return (s - s.mean()) / s.std()


def mz(d, task, g, ref=None):                               # composite: mean of z-scored features, higher = worse
    ref = d if ref is None else ref
    return pd.concat([SGN[g] * (d[f"{task}_{f}"] - ref[f"{task}_{f}"].mean()) / ref[f"{task}_{f}"].std() for f in SETS[g]], axis=1).mean(axis=1, skipna=False)


def check(section, quantity, value, tol=1e-6):
    ref = NUM.loc[(section, quantity), "estimate"]
    assert abs(ref - value) < tol, f"{quantity}: figure {value:.6f} vs manuscript_numbers {ref:.6f}"


def ptxt(p): return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def mean_ci(x):
    x = np.asarray(x, float); m = x.mean(); h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return m, m - h, m + h


class Canvas:
    """Axes placed in inches from the top-left corner."""
    def __init__(self, w, h): self.w, self.h = w, h; self.fig = plt.figure(figsize=(w, h))
    def ax(self, x, y, w, h, **kw): return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)
    def text(self, x, y, s, **kw): return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)
    def panel(self, x, y, letter, title):
        self.text(x, y, letter, fontsize=9.5, fontweight="bold", va="top", ha="left")
        self.text(x + 0.19, y + 0.012, title, fontsize=7.5, fontweight="bold", va="top", ha="left")
    def save(self, name):
        self.fig.savefig(f"{OUT}/{name}.pdf"); self.fig.savefig(f"{OUT}/{name}.png", dpi=DPI); plt.close(self.fig)


def domain_legend(cv, x, y, extra=()):
    h = [Line2D([], [], ls="none", marker=MRK[d], ms=4.6, mfc=COL[d], mec="white", mew=0.4, label=d) for d in COL] + list(extra)
    cv.fig.legend(handles=h, loc="upper left", bbox_to_anchor=(x / cv.w, 1 - y / cv.h), ncol=len(h), handletextpad=0.2, columnspacing=1.1, borderpad=0, borderaxespad=0)


def feature_scatter(ax, x, y, feats, hollow=None, s=17):
    for i, f in enumerate(feats):
        d = domain(f); empty = hollow is not None and hollow[i]
        ax.scatter(x[i], y[i], s=s, marker=MRK[d], facecolor="white" if empty else COL[d], edgecolor=COL[d] if empty else "white", linewidth=0.9 if empty else 0.5, zorder=3)


# ---------------------------------------------------------------- data
df = pd.read_csv(DATA + "/final_merged_data.csv", sep=";"); df["med"] = df["Medication Condition"].str.lower().str.strip()
off = df[df.med == "off"].copy(); on = df[df.med == "on"].copy()
res = pd.read_csv(DATA + "/aggregated/clusterrobust_vs_pooled_bivariate.csv"); res["base"] = res.Feature.str.split("_", n=1).str[1]
pdc = pd.read_csv(DATA + "/aggregated/fig1B_pd_concordance.csv")
assert len(res) == 46 and (res.cl_q < 0.05).sum() == 14 and all(res.Domain == res.base.map(domain))
TASK = {"hm": "Hand movements", "ft": "Finger tapping"}
NTXT = {t: (lambda g: f"{g.N.min()}–{g.N.max()} hands, {g.npatients.min()}–{g.npatients.max()} patients" if g.N.min() != g.N.max()
            else f"{g.N.min()} hands, {g.npatients.min()} patients")(res[res.Task == t]) for t in TASK}

# ================================================================ FIGURE 1
cv = Canvas(7.2, 7.95)

# ---- A: all 23 features in both tasks
cv.panel(0.05, 0.05, "A", "Feature-level associations with putaminal DaT binding")
rows, y = [], 0.0
for title, feats in BLOCKS:
    rows.append((y, None, title)); y += 1
    for f in feats: rows.append((y, f, None)); y += 1
    y += 0.45
ymax = y - 0.45
XA, WA, YA, HA = (1.50, 2.66), 1.06, 0.62, 3.93
for k, task in enumerate(TASK):
    ax = cv.ax(XA[k], YA, WA, HA); r_ = res[res.Task == task].set_index("base")
    for yy, f, title in rows:
        if f is None: continue
        b, q, d = r_.loc[f, "beta"], r_.loc[f, "cl_q"], domain(f); sig = q < 0.05
        ax.plot([-0.62, 0.62], [yy, yy], color=GRID, lw=0.5, zorder=0)
        ax.plot([0, b], [yy, yy], color=COL[d], lw=1.1 if sig else 0.8, alpha=1 if sig else 0.5, solid_capstyle="butt", zorder=2)
        ax.scatter(b, yy, s=27 if sig else 11, marker=MRK[d], facecolor=COL[d], edgecolor=INK if sig else "none", linewidth=0.7, alpha=1 if sig else 0.6, zorder=3)
        SRC.append(dict(figure=1, panel="A", item=f"{task}_{f}", x=b, q=q, n=r_.loc[f, "N"]))
    ax.axvline(0, color=INK2, lw=0.6, zorder=1); ax.set_xlim(-0.62, 0.62); ax.set_ylim(ymax + 0.2, -0.6)
    ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title(TASK[task], fontsize=7, fontweight="bold", pad=11); ax.text(0.5, 1.008, NTXT[task], transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=INK2)
    if k == 0:
        for yy, f, title in rows:
            if f is None: ax.text(-1.40 / WA, yy, title, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.5, fontweight="bold")
            else: ax.text(-0.06, yy, NAME[f] + ("" if f in IN_COMPOSITE else " †"), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.5)
cv.text(XA[0] + (XA[1] + WA - XA[0]) / 2, YA + HA + 0.24, "Standardized β (feature on DaT binding)", ha="center", va="top", fontsize=7)
cv.text(XA[0], YA + HA + 0.40, "← higher as DaT binding falls", ha="left", va="top", fontsize=6, color=INK2)
cv.text(XA[1] + WA, YA + HA + 0.40, "lower as DaT binding falls →", ha="right", va="top", fontsize=6, color=INK2)
domain_legend(cv, 0.10, YA + HA + 0.62, extra=[Line2D([], [], ls="none", marker="o", ms=5, mfc="#b5b5b5", mec=INK, mew=0.7, label="FDR q < 0.05")])
cv.text(0.10, YA + HA + 0.80, "† not part of a domain composite", fontsize=6, color=INK2, va="top")

# ---- B: full cohort vs Parkinson's disease subset (Diagnose == "PD", n = 20)
XB, XC, YB, WS = 4.42, 5.98, 0.50, 1.14
cv.panel(XB - 0.42, 0.05, "B", "Parkinson's disease")
ax = cv.ax(XB, YB, WS, WS); lim = (-0.62, 0.62); ax.plot(lim, lim, ls=(0, (3, 2)), color="#9a9a9a", lw=0.7, zorder=1)
pf = pdc.Feature.str.split("_", n=1).str[1].tolist(); feature_scatter(ax, pdc.beta_all.values, pdc.beta_pd.values, pf, s=13)
rB = pearsonr(pdc.beta_all, pdc.beta_pd)[0]; assert round(rB, 2) == 0.93
ax.text(0.05, 0.97, f"r = {rB:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
ax.set_xlabel("β, full cohort"); ax.set_ylabel("β, PD subset", labelpad=1)
SRC += [dict(figure=1, panel="B", item=f, x=a, y=b) for f, a, b in zip(pdc.Feature, pdc.beta_all, pdc.beta_pd)]

# ---- C: finger tapping vs hand movements
cv.panel(XC - 0.42, 0.05, "C", "Task comparison")
ax = cv.ax(XC, YB, WS, WS); piv = res.pivot_table(index="base", columns="Task", values="beta")
ax.axhline(0, color=GRID, lw=0.6, zorder=0); ax.axvline(0, color=GRID, lw=0.6, zorder=0); ax.plot(lim, lim, ls=(0, (3, 2)), color="#9a9a9a", lw=0.7, zorder=1)
feature_scatter(ax, piv.ft.values, piv.hm.values, piv.index.tolist(), s=13)
rC = pearsonr(piv.ft, piv.hm)[0]; assert round(rC, 2) == 0.66 and len(piv) == 23
ax.text(0.05, 0.97, f"r = {rC:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
ax.set_xlabel("β, finger tapping"); ax.set_ylabel("β, hand movements", labelpad=1)
SRC += [dict(figure=1, panel="C", item=f, x=a, y=b) for f, a, b in zip(piv.index, piv.ft, piv.hm)]

# ---- D: domain composites by task (full cohort and PD subset)
YD, HD, XD, WD = 2.62, 1.52, (4.86, 6.04), 1.06
cv.panel(XB - 0.42, YD - 0.57, "D", "Domain composites by task")
for k, task in enumerate(TASK):
    ax = cv.ax(XD[k], YD, WD, HD); ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    for i, g in enumerate(SETS):
        c, mk = COL[CDOM[g]], MRK[CDOM[g]]
        for lab, dy, full in [("all", -0.17, True), ("PD subset", 0.17, False)]:
            r_ = NUM.loc[("1 DaT coupling", f"{lab} | {task} | {g}")]
            ax.plot([r_.ci_low, r_.ci_high], [i + dy] * 2, color=c, lw=1.5 if full else 0.9, solid_capstyle="butt", zorder=2)
            ax.scatter(r_.estimate, i + dy, s=30 if full else 22, marker=mk, facecolor=c if full else "white", edgecolor="white" if full else c, linewidth=0.5 if full else 1.0, zorder=3)
            SRC.append(dict(figure=1, panel="D", item=f"{lab} | {task} | {g}", x=r_.estimate, lo=r_.ci_low, hi=r_.ci_high, p=r_.p, n=r_.n))
    ax.set_xlim(-0.85, 0.6); ax.set_ylim(3.6, -0.6); ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks(range(4)); ax.tick_params(axis="y", length=0)
    ax.set_yticklabels([CLAB[g] for g in SETS] if k == 0 else []); ax.spines["left"].set_visible(False)
    nA, nP = NUM.loc[("1 DaT coupling", f"all | {task} | speed"), "n"], NUM.loc[("1 DaT coupling", f"PD subset | {task} | speed"), "n"]
    ax.set_title(TASK[task], fontsize=7, fontweight="bold", pad=11); ax.text(0.5, 1.02, f"n = {nA:.0f} (PD: {nP:.0f}) patients", transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=INK2)
cv.text(XD[0] + (XD[1] + WD - XD[0]) / 2, YD + HD + 0.24, "Standardized β (composite on DaT binding), 95% CI", ha="center", va="top", fontsize=7)
cv.text(XD[0], YD + HD + 0.40, "← worse as DaT binding falls", ha="left", va="top", fontsize=6, color=INK2)
hD = [Line2D([], [], color="#8a8a8a", lw=1.5, marker="o", ms=4.8, mfc="#8a8a8a", mec="white", mew=0.4, label="Full cohort"),
      Line2D([], [], color="#8a8a8a", lw=0.9, marker="o", ms=4.2, mfc="white", mec="#8a8a8a", mew=1.0, label="Parkinson's disease")]
cv.fig.legend(handles=hD, loc="upper left", bbox_to_anchor=(XD[0] / cv.w, 1 - (YD + HD + 0.58) / cv.h), ncol=2, handletextpad=0.4, columnspacing=1.2, borderpad=0, borderaxespad=0, handlelength=1.6)

# ---- E: partial regression plots of four composites
YE, WE = 6.12, 1.36
cv.panel(0.05, YE - 0.50, "E", "Composite scores against DaT binding (age-adjusted, one point per hand)")
for k, (task, g) in enumerate([("hm", "variability_CV"), ("hm", "speed"), ("ft", "amplitude"), ("ft", "speed")]):
    L = off[[PID, DAT, "Age", "Diagnose"]].assign(y=mz(off, task, g)).dropna(subset=[PID, DAT, "Age", "y"]).copy()
    L["y"] = z(L.y); L["d"] = z(L[DAT]); L["a"] = z(L.Age)
    m = smf.ols("y ~ d + a", L).fit(cov_type="cluster", cov_kwds={"groups": L[PID]}); b = m.params["d"]; check("1 DaT coupling", f"all | {task} | {g}", b)
    rx = smf.ols("d ~ a", L).fit().resid; ry = smf.ols("y ~ a", L).fit().resid; ispd = (L.Diagnose == "PD").values; c, mk = COL[CDOM[g]], MRK[CDOM[g]]   # PD subset: 20 patients (18 idiopathic, 2 juvenile onset)
    ax = cv.ax(0.50 + k * 1.72, YE, WE, WE)
    ax.scatter(rx[ispd], ry[ispd], s=12, marker=mk, facecolor=c, edgecolor="white", linewidth=0.4, alpha=0.9, zorder=3)
    ax.scatter(rx[~ispd], ry[~ispd], s=11, marker=mk, facecolor="white", edgecolor=c, linewidth=0.8, zorder=3)
    xx = np.array([rx.min(), rx.max()]); ax.plot(xx, b * xx, color=INK, lw=1.1, zorder=4)
    ax.set_title(f"{TASK[task]}: {CLAB[g][0].lower() + CLAB[g][1:]}", fontsize=7, fontweight="bold", pad=11)
    ax.text(0.5, 1.02, f"β = {b:.2f}, {ptxt(m.pvalues['d'])}".replace("-", "−"), transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xlabel("DaT binding (z)"); ax.set_ylabel("Composite (z, higher = worse)" if k == 0 else "", labelpad=1)
    ax.set_xlim(-2.9, 2.9); ax.set_ylim(-2.9, 3.6); ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    assert rx.abs().max() < 2.9 and ry.min() > -2.9 and ry.max() < 3.6, (task, g, rx.abs().max(), ry.min(), ry.max())
    SRC += [dict(figure=1, panel="E", item=f"{task} | {g}", x=a, y=b_, note="Parkinson's disease" if pd_ else "other diagnosis") for a, b_, pd_ in zip(rx, ry, ispd)]
hE = [Line2D([], [], ls="none", marker="o", ms=4.2, mfc="#8a8a8a", mec="white", mew=0.4, label="Parkinson's disease"),
      Line2D([], [], ls="none", marker="o", ms=3.8, mfc="white", mec="#8a8a8a", mew=0.9, label="Other diagnosis")]
cv.fig.legend(handles=hE, loc="upper right", bbox_to_anchor=(7.12 / cv.w, 1 - (YE - 0.50) / cv.h), ncol=2, handletextpad=0.2, columnspacing=1.1, borderpad=0, borderaxespad=0)
cv.save("Figure_1")

# ================================================================ FIGURE 2
def ld(e, b, idc):
    E = pd.read_csv(f"{CA}/{e}", index_col=idc); B = pd.read_csv(f"{CA}/{b}", index_col=idc)
    for d in (E, B): d.columns = d.columns.str.lower()
    E = E[~E.index.duplicated()]; B = B[~B.index.duplicated()]; ix = E.index.intersection(B.index); return E.loc[ix], B.loc[ix]


def change_forest(ax, CH, xlim, first, rng, tag):
    ax.axvline(0, color=INK2, lw=0.6, zorder=1); out = []
    for i, g in enumerate(SETS):
        c, mk = COL[CDOM[g]], MRK[CDOM[g]]; v = CH[g].values; m, lo, hi = mean_ci(v); ins = (v > xlim[0]) & (v < xlim[1])
        ax.scatter(v[ins], i + rng.uniform(-0.24, 0.24, ins.sum()), s=4, marker="o", facecolor=c, edgecolor="none", alpha=0.28, zorder=2)
        for val in v[~ins]:                                  # values beyond the axis: arrowhead at the edge, reported in the caption
            ax.scatter(xlim[1] - 0.10 if val > 0 else xlim[0] + 0.10, i - 0.24, s=10, marker=">" if val > 0 else "<", facecolor=c, edgecolor="none", alpha=0.7, zorder=2)
            OUTSIDE.append((tag, g, round(float(val), 2)))
        ax.plot([lo, hi], [i, i], color=INK, lw=1.2, solid_capstyle="butt", zorder=4)                           # 95% CI with end caps
        for e in (lo, hi): ax.plot([e, e], [i - 0.17, i + 0.17], color=INK, lw=1.0, solid_capstyle="butt", zorder=4)
        ax.scatter(m, i, s=15, marker=mk, facecolor=c, edgecolor=INK, linewidth=0.6, zorder=5); out.append((g, m, lo, hi))   # mean
    ax.set_xlim(xlim); ax.set_ylim(3.6, -0.6); ax.set_yticks(range(4)); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_yticklabels([CLAB[g] for g in SETS] if first else []); return out


rng = np.random.default_rng(1); OUTSIDE = []
cv = Canvas(7.2, 5.55)

# ---- A: change by domain in the levodopa and DBS cohorts
XF, WF, YA2, HF = (0.95, 2.50), 1.42, 0.62, 1.50
cv.panel(0.05, 0.05, "A", "Therapy-induced change by domain (Datasets 2 and 3)")
for k, (lab, head, files) in enumerate([("levodopa", "Levodopa", ("medication_raw_effect_hand_opening.csv", "medication_baseline_hand_opening.csv", "Patient_ID")),
                                        ("DBS", "Subthalamic DBS", ("all_patients_raw_dbs_effect_Bilateral_Average.csv", "all_patients_baseline_values_Bilateral_Average.csv", "PatientID"))]):
    E, B = ld(*files)
    CH = pd.DataFrame({g: pd.concat([-SGN[g] * E[f] / B[f].std() for f in SETS[g]], axis=1).mean(axis=1) for g in SETS}).dropna()
    ax = cv.ax(XF[k], YA2, WF, HF)
    for g, m, lo, hi in change_forest(ax, CH, (-3.3, 4.8), k == 0, rng, lab):
        check("2 therapy response", f"{lab} | {g} improvement (baseline SD)", m); SRC.append(dict(figure=2, panel="A", item=f"{lab} | {g}", x=m, lo=lo, hi=hi, n=len(CH)))
    ax.set_xticks([-2, 0, 2, 4]); ax.set_title(head, fontsize=7, fontweight="bold", pad=11)
    ax.text(0.5, 1.02, f"n = {len(CH)} patients", transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=INK2)
cv.text(XF[0] + (XF[1] + WF - XF[0]) / 2, YA2 + HF + 0.24, "Change with therapy (baseline SD), mean and 95% CI", ha="center", va="top", fontsize=7)
cv.text(XF[1] + WF, YA2 + HF + 0.40, "improvement →", ha="right", va="top", fontsize=6, color=INK2)

# ---- B: levodopa vs DBS, feature level
XS, WS2 = 4.80, 1.95
cv.panel(XS - 0.52, 0.05, "B", "Levodopa vs DBS, one point per feature")
ax = cv.ax(XS, 0.50, WS2, 1.62); feats = FEAT.index.tolist(); assert len(feats) == 23
ax.axhline(0, color=GRID, lw=0.6, zorder=0); ax.axvline(0, color=GRID, lw=0.6, zorder=0)
feature_scatter(ax, FEAT.levo_median_pct.values, FEAT.dbs_median_pct.values, feats)
rL = pearsonr(FEAT.levo_median_pct, FEAT.dbs_median_pct)[0]; assert round(rL, 2) == 0.66
ax.text(0.04, 0.97, f"r = {rL:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
ax.set_xlim(-22, 24); ax.set_ylim(-40, 66); ax.set_xticks([-20, -10, 0, 10, 20]); ax.set_yticks([-25, 0, 25, 50])
ax.set_xlabel("Levodopa: median change (%)"); ax.set_ylabel("DBS: median change (%)", labelpad=1)
ax.text(-6.5, -27, "SD features", fontsize=6, color=INK2, ha="left", va="center")
SRC += [dict(figure=2, panel="B", item=f, x=a, y=b) for f, a, b in zip(feats, FEAT.levo_median_pct, FEAT.dbs_median_pct)]

# ---- C: DaT coupling vs standardized therapy effect, feature level
YC2, XC2, WC = 3.33, (0.50, 2.22), 1.42
cv.panel(0.05, YC2 - 0.57, "C", "DaT coupling vs therapy effect, one point per feature")
xb = FEAT.trait_beta_hm.abs().values
for k, (col, head, n, top, yt, ref) in enumerate([("levo_dz", "Levodopa", 122, 0.85, [0, 0.2, 0.4, 0.6, 0.8], -0.52), ("dbs_dz", "Subthalamic DBS", 15, 1.75, [0, 0.5, 1.0, 1.5], -0.49)]):
    ax = cv.ax(XC2[k], YC2, WC, 1.42); yv = FEAT[col].abs().values
    sl, ic = np.polyfit(xb, yv, 1); xx = np.array([0.03, 0.5]); ax.plot(xx, ic + sl * xx, color="#9a9a9a", lw=0.8, zorder=1)
    feature_scatter(ax, xb, yv, feats, hollow=(FEAT[col] < 0).values)
    r = pearsonr(xb, yv)[0]; assert round(r, 2) == ref
    ax.text(0.96, 0.97, f"r = {r:.2f}".replace("-", "−"), transform=ax.transAxes, va="top", ha="right", fontsize=6.5)
    ax.set_xlim(0, 0.53); ax.set_ylim(0, top); ax.set_xticks([0, 0.25, 0.5]); ax.set_xticklabels(["0", "0.25", "0.5"]); ax.set_yticks(yt); ax.set_title(head, fontsize=7, fontweight="bold", pad=11)
    ax.text(0.5, 1.02, f"n = {n} patients", transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_ylabel("|Standardized change| (dz)" if k == 0 else "", labelpad=1)
    SRC += [dict(figure=2, panel="C", item=f"{col} | {f}", x=a, y=b, note="change toward worse" if neg else "") for f, a, b, neg in zip(feats, xb, yv, FEAT[col] < 0)]
cv.text(XC2[0] + (XC2[1] + WC - XC2[0]) / 2, YC2 + 1.42 + 0.24, "|Standardized β| with DaT binding (hand movements, Dataset 1)", ha="center", va="top", fontsize=7)

# ---- D: OFF-ON change within Dataset 1
XG, WG = (4.72, 5.98), 1.14
cv.panel(XS - 0.92, YC2 - 0.57, "D", "Levodopa-induced change within Dataset 1")
key = [PID, "Hand_Performed"]; o = off.set_index(key); n_ = on.set_index(key); ix = o.index.intersection(n_.index); o = o.loc[ix]; n_ = n_.loc[ix]
for k, task in enumerate(TASK):
    CH = pd.DataFrame({g: (mz(o, task, g) - mz(n_, task, g, ref=o)).groupby(level=0).mean() for g in SETS}).dropna()
    ax = cv.ax(XG[k], YC2, WG, 1.42)
    for g, m, lo, hi in change_forest(ax, CH, (-2.6, 3.1), k == 0, rng, "Dataset 1 " + task):
        check("3 within Dataset 1", f"all paired | {task} | {g} improvement ON vs OFF (OFF SD)", m); SRC.append(dict(figure=2, panel="D", item=f"{task} | {g}", x=m, lo=lo, hi=hi, n=len(CH)))
    ax.set_xticks([-2, 0, 2]); ax.set_title(TASK[task], fontsize=7, fontweight="bold", pad=11)
    ax.text(0.5, 1.02, f"n = {len(CH)} patients", transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=INK2)
cv.text(XG[0] + (XG[1] + WG - XG[0]) / 2, YC2 + 1.42 + 0.24, "Change ON vs OFF (OFF-state SD), mean and 95% CI", ha="center", va="top", fontsize=7)
cv.text(XG[1] + WG, YC2 + 1.42 + 0.40, "improvement →", ha="right", va="top", fontsize=6, color=INK2)

domain_legend(cv, 0.10, 5.33, extra=[Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec="#8a8a8a", mew=0.9, label="Panel C: change toward worse performance"),
                                     Line2D([], [], ls="none", marker="o", ms=2.6, mfc="#b5b5b5", mec="none", label="Panels A, D: individual patients"),
                                     Line2D([], [], color=INK, lw=1.2, marker="o", ms=3.6, mfc="#b5b5b5", mec=INK, mew=0.6, label="Panels A, D: mean and 95% CI")])
cv.save("Figure_2")

pd.DataFrame(SRC).to_csv(f"{HERE}/figures_source_data.csv", index=False)
print("Figure 1: r(full vs PD) = %.3f, r(FT vs HM) = %.3f | Figure 2: r(levodopa vs DBS) = %.3f" % (rB, rC, rL))
print("patient values beyond the plotted range:", OUTSIDE)
print("all plotted composite estimates match manuscript_numbers.csv; written to", OUT)
