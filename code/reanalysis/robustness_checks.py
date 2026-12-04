"""Independent re-derivation of the key results of task_state_within.py with different choices:
mean-of-z composites (no PCA), the manuscript's own domain taxonomy with median imputation, fully interacted models, raw-value sanity checks."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import ttest_rel, wilcoxon
ROOT=sys.argv[1]; PID="Patient ID"; DAT="Contralateral_Putamen_Z"
df=pd.read_csv(ROOT+"/data/final_merged_data.csv",sep=";"); df["med"]=df["Medication Condition"].str.lower().str.strip()
off=df[df.med=="off"].copy(); on=df[df.med=="on"].copy()
z=lambda s:(s-s.mean())/s.std()
SETS={"Variability_CV":["cvamplitude","cvspeed","cvrmsvelocity","cvopeningspeed","cvclosingspeed"],"Variability_SD":["stdamplitude","stdspeed","stdrmsvelocity","stdopeningspeed","stdclosingspeed"],"Speed":["meanspeed","meanrmsvelocity","meanopeningspeed","meanclosingspeed","rate"]}
def mz(d,task,g,ref=None):                       # mean of z-scores, oriented so higher = worse
    ref=d if ref is None else ref; sgn=-1 if g=="Speed" else 1
    return pd.concat([sgn*(d[f"{task}_{f}"]-ref[f"{task}_{f}"].mean())/ref[f"{task}_{f}"].std() for f in SETS[g]],axis=1).mean(axis=1,skipna=False)
def fit(L,formula): 
    L=L.dropna().copy(); return smf.ols(formula,L).fit(cov_type="cluster",cov_kwds={"groups":L[PID]}),L
print("A) mean-of-z composites vs DaT (age-adjusted, cluster-robust), all OFF hands and PD only")
for lab,sub in [("all",off),("PD",off[off.Diagnose=="PD"])]:
    for task in ["hm","ft"]:
        out=[]
        for g in SETS:
            L=sub[[PID,DAT,"Age"]].assign(y=mz(sub,task,g)); L=L.dropna(); L["y"]=z(L.y); L["d"]=z(L[DAT]); L["a"]=z(L.Age)
            m,_=fit(L,"y ~ d + a"); out.append(f"{g} {m.params['d']:+.2f} (p={m.pvalues['d']:.3f})")
        print(f"  {lab:3s} {task}: "+" | ".join(out)+f" | n={L[PID].nunique()}")
print("B) domain difference within task, fully interacted (DaT and age by domain), same hands")
for task in ["hm","ft"]:
    for g1,g2 in [("Variability_CV","Speed"),("Variability_SD","Speed")]:
        base=off[[PID,DAT,"Age"]].copy(); a=mz(off,task,g1); b=mz(off,task,g2); ok=a.notna()&b.notna()
        L=pd.concat([base[ok].assign(y=z(a[ok]),dom="A"),base[ok].assign(y=z(b[ok]),dom="B")]); L["d"]=z(L[DAT]); L["a"]=z(L.Age)
        m,_=fit(L,"y ~ d*C(dom,Treatment('B')) + a*C(dom,Treatment('B'))"); k=[c for c in m.params.index if c.startswith("d:")][0]
        print(f"  {task} {g1} slope {m.params['d']+m.params[k]:+.3f} vs {g2} slope {m.params['d']:+.3f}: difference {m.params[k]:+.3f}, 95% CI [{m.conf_int().loc[k,0]:+.2f}, {m.conf_int().loc[k,1]:+.2f}], p={m.pvalues[k]:.3f}, patients {L[PID].nunique()}")
print("C) manuscript taxonomy + median imputation (as verify_fig3_naive.py: 16 variability vs 6 speed features, PC1), HM: difference test")
def dom(b):
    b=b.lower()
    if any(k in b for k in ['cv','std','range','decay','regularity']): return 'Variability'
    if 'amplitude' in b: return 'Amplitude'
    if any(k in b for k in ['speed','velocity','rate','duration','frequency']): return 'Speed'
def pc(task,d_):
    cols=[c for c in off.columns if c.startswith(task+"_") and dom(c.split("_",1)[1])==d_]; M=off[cols]*(-1 if d_=="Speed" else 1)
    X=M.fillna(M.median()); X=(X-X.mean())/X.std(ddof=0); U,S,Vt=np.linalg.svd(X.values,full_matrices=False); v=Vt[0]; v=-v if v.mean()<0 else v
    return pd.Series(X.values@v,index=off.index),len(cols)
for task in ["hm","ft"]:
    (a,na),(b,nb)=pc(task,"Variability"),pc(task,"Speed"); base=off[[PID,DAT,"Age"]]
    L=pd.concat([base.assign(y=z(a),dom="A"),base.assign(y=z(b),dom="B")]); L["d"]=z(L[DAT]); L["a"]=z(L.Age)
    m,_=fit(L,"y ~ d*C(dom,Treatment('B')) + a*C(dom,Treatment('B'))"); k=[c for c in m.params.index if c.startswith("d:")][0]
    print(f"  {task}: variability({na}) slope {m.params['d']+m.params[k]:+.3f} vs speed({nb}) slope {m.params['d']:+.3f}: difference {m.params[k]:+.3f}, p={m.pvalues[k]:.3f}, hands {len(L)//2}")
print("D) within-patient levodopa response in Dataset 1 (patient means of both hands), mean-of-z composites scaled on OFF")
key=[PID,"Hand_Performed"]; o=off.set_index(key); n_=on.set_index(key); ix=o.index.intersection(n_.index); o=o.loc[ix]; n_=n_.loc[ix]
print("  raw sanity, PD patients, hm_meanspeed OFF vs ON mean:",round(o[o.Diagnose=='PD'].hm_meanspeed.mean(),3),"->",round(n_[o.Diagnose=='PD'].hm_meanspeed.mean(),3),"| hm_cvspeed:",round(o[o.Diagnose=='PD'].hm_cvspeed.mean(),3),"->",round(n_[o.Diagnose=='PD'].hm_cvspeed.mean(),3))
for lab,mask in [("all paired",o.Diagnose.notna()),("PD only",o.Diagnose=="PD")]:
    for task in ["hm","ft"]:
        ch={}
        for g in SETS: ch[g]=(mz(o[mask],task,g)-mz(n_[mask],task,g,ref=o[mask])).groupby(level=0).mean()     # >0 = improvement, in OFF-SD units
        C=pd.DataFrame(ch).dropna(); txt=[]
        for g in SETS: txt.append(f"{g} {C[g].mean():+.2f} SD (dz {C[g].mean()/C[g].std():.2f}, p={wilcoxon(C[g]).pvalue:.3f})")
        d1=ttest_rel(C.Speed,C.Variability_CV)
        print(f"  {lab:10s} {task}: "+" | ".join(txt)+f" | speed vs CV-variability improvement: diff {(C.Speed-C.Variability_CV).mean():+.2f} SD, paired t p={d1.pvalue:.3f} | n={len(C)}")
print("E) Datasets 2 and 3: improvement in baseline-SD units, speed vs CV-variability composite (mean of features), paired within patient")
CA=ROOT+"/data/intervention_cohorts"
def ld(e,b,idc):
    E=pd.read_csv(f"{CA}/{e}",index_col=idc); B=pd.read_csv(f"{CA}/{b}",index_col=idc)
    for d in (E,B): d.columns=d.columns.str.lower()
    E=E[~E.index.duplicated()]; B=B[~B.index.duplicated()]; ix=E.index.intersection(B.index); return E.loc[ix],B.loc[ix]
for lab,(E,B) in [("levodopa",ld("medication_raw_effect_hand_opening.csv","medication_baseline_hand_opening.csv","Patient_ID")),("DBS",ld("all_patients_raw_dbs_effect_Bilateral_Average.csv","all_patients_baseline_values_Bilateral_Average.csv","PatientID"))]:
    imp={}
    for g in SETS:
        sgn=1 if g=="Speed" else -1
        imp[g]=pd.concat([sgn*E[f]/B[f].std() for f in SETS[g]],axis=1).mean(axis=1)
    C=pd.DataFrame(imp).dropna(); t=ttest_rel(C.Speed,C.Variability_CV)
    print(f"  {lab:8s} n={len(C)}: "+" | ".join(f"{g} {C[g].mean():+.2f} SD (dz {C[g].mean()/C[g].std():.2f}, p={wilcoxon(C[g]).pvalue:.4f})" for g in SETS)+f" | speed minus CV-variability: {(C.Speed-C.Variability_CV).mean():+.2f} SD, paired t p={t.pvalue:.4f}")
