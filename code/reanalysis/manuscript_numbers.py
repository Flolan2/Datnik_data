"""Numbers quoted in the manuscript. One method throughout: domain composites = mean of z-scored features,
oriented so that higher = worse; z-standardised OLS, age-adjusted, SE clustered by patient; fully interacted stacked models for slope differences."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import ttest_rel, wilcoxon, pearsonr
ROOT=sys.argv[1]; PID="Patient ID"; DAT="Contralateral_Putamen_Z"; CA=ROOT+"/data/intervention_cohorts"; rows=[]
df=pd.read_csv(ROOT+"/data/final_merged_data.csv",sep=";"); df["med"]=df["Medication Condition"].str.lower().str.strip()
off=df[df.med=="off"].copy(); on=df[df.med=="on"].copy(); z=lambda s:(s-s.mean())/s.std()
SETS={"variability_CV":["cvamplitude","cvspeed","cvrmsvelocity","cvopeningspeed","cvclosingspeed"],"variability_SD":["stdamplitude","stdspeed","stdrmsvelocity","stdopeningspeed","stdclosingspeed"],"speed":["meanspeed","meanrmsvelocity","meanopeningspeed","meanclosingspeed","rate"],"amplitude":["meanamplitude"]}
SGN={"variability_CV":1,"variability_SD":1,"speed":-1,"amplitude":-1}
def mz(d,task,g,ref=None):
    ref=d if ref is None else ref
    return pd.concat([SGN[g]*(d[f"{task}_{f}"]-ref[f"{task}_{f}"].mean())/ref[f"{task}_{f}"].std() for f in SETS[g]],axis=1).mean(axis=1,skipna=False)
def fit(L,f): L=L.dropna().copy(); return smf.ols(f,L).fit(cov_type="cluster",cov_kwds={"groups":L[PID]}),L
def add(sec,what,est,lo=np.nan,hi=np.nan,p=np.nan,n=np.nan,extra=""): rows.append(dict(section=sec,quantity=what,estimate=est,ci_low=lo,ci_high=hi,p=p,n=n,note=extra))
for lab,sub in [("all",off),("PD subset",off[off.Diagnose=="PD"])]:
    for task in ["hm","ft"]:
        for g in SETS:
            L=sub[[PID,DAT,"Age"]].assign(y=mz(sub,task,g)).dropna(); L["y"]=z(L.y); L["d"]=z(L[DAT]); L["a"]=z(L.Age); m,_=fit(L,"y ~ d + a"); ci=m.conf_int().loc["d"]
            add("1 DaT coupling",f"{lab} | {task} | {g}",m.params["d"],ci[0],ci[1],m.pvalues["d"],L[PID].nunique(),f"{len(L)} hands")
def diff(task,g1,g2,sub=off):
    base=sub[[PID,DAT,"Age"]]; a=mz(sub,task,g1); b=mz(sub,task,g2); ok=a.notna()&b.notna()
    L=pd.concat([base[ok].assign(y=z(a[ok]),dom="A"),base[ok].assign(y=z(b[ok]),dom="B")]); L["d"]=z(L[DAT]); L["a"]=z(L.Age)
    m,_=fit(L,"y ~ d*C(dom,Treatment('B')) + a*C(dom,Treatment('B'))"); k=[c for c in m.params.index if c.startswith("d:")][0]; ci=m.conf_int().loc[k]
    add("1 slope difference",f"{task} | {g1} minus {g2}",m.params[k],ci[0],ci[1],m.pvalues[k],L[PID].nunique())
for task in ["hm","ft"]:
    for g1 in ["variability_CV","variability_SD","amplitude"]: diff(task,g1,"speed")
both=[p for p,g in off.groupby(PID) if g.ft_meanamplitude.notna().any() and g.hm_meanamplitude.notna().any()]; ob=off[off[PID].isin(both)]
for g in SETS:
    a=mz(ob,"hm",g); b=mz(ob,"ft",g); ok=a.notna()&b.notna(); base=ob[[PID,DAT,"Age"]]
    L=pd.concat([base[ok].assign(y=z(a[ok]),task="A"),base[ok].assign(y=z(b[ok]),task="B")]); L["d"]=z(L[DAT]); L["a"]=z(L.Age)
    m,_=fit(L,"y ~ d*C(task,Treatment('B')) + a*C(task,Treatment('B'))"); k=[c for c in m.params.index if c.startswith("d:")][0]; ci=m.conf_int().loc[k]
    add("1 task difference",f"{g} | hm minus ft",m.params[k],ci[0],ci[1],m.pvalues[k],L[PID].nunique())
def ld(e,b,idc):
    E=pd.read_csv(f"{CA}/{e}",index_col=idc); B=pd.read_csv(f"{CA}/{b}",index_col=idc)
    for d in (E,B): d.columns=d.columns.str.lower()
    E=E[~E.index.duplicated()]; B=B[~B.index.duplicated()]; ix=E.index.intersection(B.index); return E.loc[ix],B.loc[ix]
for lab,(E,B) in [("levodopa",ld("medication_raw_effect_hand_opening.csv","medication_baseline_hand_opening.csv","Patient_ID")),("DBS",ld("all_patients_raw_dbs_effect_Bilateral_Average.csv","all_patients_baseline_values_Bilateral_Average.csv","PatientID"))]:
    CH=pd.DataFrame({g:pd.concat([-SGN[g]*E[f]/B[f].std() for f in SETS[g]],axis=1).mean(axis=1) for g in SETS}).dropna()
    for g in SETS: add("2 therapy response",f"{lab} | {g} improvement (baseline SD)",CH[g].mean(),p=wilcoxon(CH[g]).pvalue,n=len(CH),extra=f"dz {CH[g].mean()/CH[g].std():.2f}")
    for g in ["variability_CV","amplitude"]:
        t=ttest_rel(CH.speed,CH[g]); d=CH.speed-CH[g]; se=d.std()/np.sqrt(len(d)); add("2 therapy response",f"{lab} | speed minus {g}",d.mean(),d.mean()-1.96*se,d.mean()+1.96*se,t.pvalue,len(CH))
key=[PID,"Hand_Performed"]; o=off.set_index(key); n_=on.set_index(key); ix=o.index.intersection(n_.index); o=o.loc[ix]; n_=n_.loc[ix]
for lab,mask in [("all paired",o.Diagnose.notna()),("PD subset",o.Diagnose=="PD")]:
    for task in ["hm","ft"]:
        CH=pd.DataFrame({g:(mz(o[mask],task,g)-mz(n_[mask],task,g,ref=o[mask])).groupby(level=0).mean() for g in SETS}).dropna()
        for g in SETS: add("3 within Dataset 1",f"{lab} | {task} | {g} improvement ON vs OFF (OFF SD)",CH[g].mean(),p=wilcoxon(CH[g]).pvalue,n=len(CH),extra=f"dz {CH[g].mean()/CH[g].std():.2f}")
        t=ttest_rel(CH.speed,CH.variability_CV); add("3 within Dataset 1",f"{lab} | {task} | speed minus variability_CV",(CH.speed-CH.variability_CV).mean(),p=t.pvalue,n=len(CH))
for task in ["hm","ft"]:
    for g in ["variability_CV","speed"]:
        so=mz(o,task,g); sn=mz(n_,task,g,ref=o); ok=so.notna()&sn.notna(); base=o.loc[ok,[DAT,"Age"]].reset_index(); sc=so[ok].std()
        L=pd.concat([base.assign(y=(so[ok]/sc).values,med="off"),base.assign(y=(sn[ok]/sc).values,med="on")]); L["d"]=z(L[DAT]); L["a"]=z(L.Age)
        m,_=fit(L,"y ~ d*C(med,Treatment('off')) + a"); k=[c for c in m.params.index if c.startswith("d:")][0]
        add("3 DaT slope OFF vs ON",f"{task} | {g}",m.params["d"],p=m.pvalues[k],n=L[PID].nunique(),extra=f"slope OFF {m.params['d']:+.2f}, ON {m.params['d']+m.params[k]:+.2f}; p = interaction")
R=pd.DataFrame(rows); R.to_csv(sys.argv[2],index=False)
pd.set_option("display.width",250); pd.set_option("display.max_colwidth",70); pd.set_option("display.float_format",lambda v:f"{v:.3f}")
print(R[["quantity","estimate","ci_low","ci_high","p","n","note"]].to_string(index=False))
