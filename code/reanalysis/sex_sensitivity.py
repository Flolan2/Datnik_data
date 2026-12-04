"""Sex as an additional covariate in the domain-composite models (Dataset 1, OFF medication).
Same models as manuscript_numbers.py (mean-of-z composites, higher = worse; z-standardised OLS, age-adjusted, SE clustered by patient), plus sex.
Usage: python3 sex_sensitivity.py <repository root> <out.csv>"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
ROOT=sys.argv[1]; PID="Patient ID"; DAT="Contralateral_Putamen_Z"
df=pd.read_csv(ROOT+"/data/final_merged_data.csv",sep=";"); off=df[df["Medication Condition"].str.lower().str.strip()=="off"].copy(); z=lambda s:(s-s.mean())/s.std()
SETS={"variability_CV":["cvamplitude","cvspeed","cvrmsvelocity","cvopeningspeed","cvclosingspeed"],"variability_SD":["stdamplitude","stdspeed","stdrmsvelocity","stdopeningspeed","stdclosingspeed"],"speed":["meanspeed","meanrmsvelocity","meanopeningspeed","meanclosingspeed","rate"],"amplitude":["meanamplitude"]}
SGN={"variability_CV":1,"variability_SD":1,"speed":-1,"amplitude":-1}
def mz(d,task,g): return pd.concat([SGN[g]*(d[f"{task}_{f}"]-d[f"{task}_{f}"].mean())/d[f"{task}_{f}"].std() for f in SETS[g]],axis=1).mean(axis=1,skipna=False)
rows=[]
for task in ["hm","ft"]:
    for g in SETS:
        L=off[[PID,DAT,"Age","Sex"]].assign(y=mz(off,task,g)).dropna().copy(); L["y"]=z(L.y); L["d"]=z(L[DAT]); L["a"]=z(L.Age); L["male"]=(L.Sex=="Male").astype(float)
        m0=smf.ols("y ~ d + a",L).fit(cov_type="cluster",cov_kwds={"groups":L[PID]}); m1=smf.ols("y ~ d + a + male",L).fit(cov_type="cluster",cov_kwds={"groups":L[PID]}); ci=m1.conf_int().loc["d"]
        rows.append(dict(task=task,composite=g,beta_age=m0.params["d"],p_age=m0.pvalues["d"],beta_age_sex=m1.params["d"],ci_low=ci[0],ci_high=ci[1],p_age_sex=m1.pvalues["d"],beta_male=m1.params["male"],p_male=m1.pvalues["male"],patients=L[PID].nunique(),women=L.groupby(PID).male.first().eq(0).sum(),hands=len(L)))
R=pd.DataFrame(rows); R.to_csv(sys.argv[2],index=False); pd.set_option("display.width",220); print(R.round(3).to_string(index=False))
print("largest change in the DaT coefficient after adding sex:",round((R.beta_age_sex-R.beta_age).abs().max(),3))
