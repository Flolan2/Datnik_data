"""Re-analysis for the DaT-kinematics manuscript (Advanced Science version).
1) Task split of feature-DaT associations   2) Levodopa vs DBS state axis   3) Within-patient levodopa response in the DaT cohort
Inputs: de-identified DaTscan-cohort table (data/final_merged_data.csv) and patient-level levodopa/DBS effect tables (data/intervention_cohorts).
Methods follow reanalysis/recompute_clusterrobust.py: z-standardised OLS, age-adjusted, standard errors clustered by patient."""
import warnings; warnings.filterwarnings("ignore")
import os, sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr, wilcoxon
ROOT=sys.argv[1]; OUT=sys.argv[2]; os.makedirs(OUT,exist_ok=True)
D1=ROOT+"/data/final_merged_data.csv"; CA=ROOT+"/data/intervention_cohorts"
PID="Patient ID"; DAT="Contralateral_Putamen_Z"; rng=np.random.default_rng(20261201)
GROUPS={"Speed":["meanspeed","meanrmsvelocity","meanopeningspeed","meanclosingspeed","rate"],
        "Amplitude":["meanamplitude"],
        "Timing":["meancycleduration","stdcycleduration","cvcycleduration","rangecycleduration"],
        "Variability_CV":["cvamplitude","cvspeed","cvrmsvelocity","cvopeningspeed","cvclosingspeed"],
        "Variability_SD":["stdamplitude","stdspeed","stdrmsvelocity","stdopeningspeed","stdclosingspeed"],
        "Decay":["amplitudedecay","velocitydecay","ratedecay"]}
G_OF={f:g for g,fs in GROUPS.items() for f in fs}; FEATS=list(G_OF)
LOWER_BETTER=[f for f in FEATS if f.startswith(("std","cv")) or "decay" in f or "cycleduration" in f]
def worse(f): return 1.0 if f in LOWER_BETTER else -1.0          # orientation: higher = worse
def fdr(p):
    p=np.asarray(p,float); n=p.size; q=np.full(n,np.nan); o=np.argsort(p); prev=1.0
    for i in range(n-1,-1,-1):
        v=min(p[o[i]]*n/(i+1.0),prev); prev=v; q[o[i]]=v
    return q
def z(s): return (s-s.mean())/s.std()
def cl_ols(d,y,extra=""):
    d=d[[y,DAT,"Age",PID]+([c for c in ["task","med"] if c in d and c in extra])].dropna().copy()
    for c in [y,DAT,"Age"]: d[c+"_z"]=z(d[c])
    d=d.rename(columns={PID:"grp",y+"_z":"y_z",DAT+"_z":"dat_z"})
    m=smf.ols("y_z ~ dat_z + Age_z"+extra,d).fit(cov_type="cluster",cov_kwds={"groups":d["grp"]})
    return m,len(d),d["grp"].nunique()
def pc1(df,cols):
    X=df[cols].dropna().copy()
    for c in cols: X[c]=z(X[c]*worse(c.split("_",1)[1]))
    U,S,Vt=np.linalg.svd(X.values,full_matrices=False); v=Vt[0]
    if v.mean()<0: v=-v
    return pd.Series(X.values@v,index=X.index), S[0]**2/(S**2).sum()*100
P=lambda *a: print(*a)
df=pd.read_csv(D1,sep=";"); df["med"]=df["Medication Condition"].astype(str).str.lower().str.strip()
off=df[df.med=="off"].copy(); on=df[df.med=="on"].copy()
pat=off.groupby(PID).first()
P("# DATASET 1: patients",pat.shape[0],"| OFF hands",len(off),"| diagnoses",pat.Diagnose.value_counts().to_dict())
both=[p for p,g in off.groupby(PID) if g["ft_meanamplitude"].notna().any() and g["hm_meanamplitude"].notna().any()]
P("patients with FT:",off[off.ft_meanamplitude.notna()][PID].nunique(),"| with HM:",off[off.hm_meanamplitude.notna()][PID].nunique(),"| with both:",len(both))

P("\n"+"="*90+"\n1) TASK SPLIT (Dataset 1, OFF medication)\n"+"="*90)
rows=[]
for label,sub in [("all",off),("PD_only",off[off.Diagnose=="PD"]),("both_tasks",off[off[PID].isin(both)])]:
    for task in ["ft","hm"]:
        for f in FEATS:
            m,n,npat=cl_ols(sub,f"{task}_{f}")
            rows.append(dict(subset=label,task=task,feature=f,group=G_OF[f],beta=m.params["dat_z"],p=m.pvalues["dat_z"],n_hands=n,n_patients=npat))
res=pd.DataFrame(rows); res["q"]=np.nan
for k,g in res.groupby(["subset","task"]): res.loc[g.index,"q"]=fdr(g.p.values)
res["aligned_beta"]=res.apply(lambda r: -r.beta*worse(r.feature),axis=1)   # >0: worse movement with lower DaT
res.to_csv(OUT+"/task_split_feature_level.csv",index=False)
summ=res.groupby(["subset","task","group"]).agg(n_feat=("beta","size"),n_sig_q05=("q",lambda x:(x<0.05).sum()),mean_abs_beta=("beta",lambda x:x.abs().mean()),mean_aligned_beta=("aligned_beta","mean"),n_patients=("n_patients","max")).round(3)
P(summ.to_string()); summ.to_csv(OUT+"/task_split_group_summary.csv")
P("\n-- domain composites (PC1, complete cases, no imputation) vs contralateral putamen DaT; beta<0 = worse with lower DaT --")
comp_rows=[]; COMP={}
for label,sub in [("all",off),("PD_only",off[off.Diagnose=="PD"])]:
    for task in ["ft","hm"]:
        for g in ["Variability_CV","Variability_SD","Speed","Timing"]:
            cols=[f"{task}_{f}" for f in GROUPS[g]]; s,ev=pc1(sub,cols); d=sub.loc[s.index].copy(); d["comp"]=s
            m,n,npat=cl_ols(d,"comp"); ci=m.conf_int().loc["dat_z"]
            comp_rows.append(dict(subset=label,task=task,group=g,beta=m.params["dat_z"],ci_lo=ci[0],ci_hi=ci[1],p=m.pvalues["dat_z"],n_hands=n,n_patients=npat,pc1_var=ev))
            if label=="all": COMP[(task,g)]=s
        m,n,npat=cl_ols(sub,f"{task}_meanamplitude"); ci=m.conf_int().loc["dat_z"]
        comp_rows.append(dict(subset=label,task=task,group="Amplitude(single)",beta=-m.params["dat_z"],ci_lo=-ci[1],ci_hi=-ci[0],p=m.pvalues["dat_z"],n_hands=n,n_patients=npat,pc1_var=np.nan))
comp=pd.DataFrame(comp_rows).round(4); P(comp.to_string(index=False)); comp.to_csv(OUT+"/task_split_composites.csv",index=False)
P("\n-- DaT x task interaction on composites (hands with both tasks; composite z-scored within task) --")
for g in ["Variability_CV","Variability_SD","Speed","Timing"]:
    a=COMP[("ft",g)]; b=COMP[("hm",g)]; idx=a.index.intersection(b.index)
    L=pd.concat([off.loc[idx,[PID,DAT,"Age"]].assign(comp=z(a.loc[idx]),task="ft"),off.loc[idx,[PID,DAT,"Age"]].assign(comp=z(b.loc[idx]),task="hm")])
    m,n,npat=cl_ols(L,"comp",extra=" + C(task) + dat_z:C(task)")
    k=[c for c in m.params.index if "dat_z:" in c][0]
    P(f"{g:15s} FT slope {m.params['dat_z']:+.3f} | HM-FT difference {m.params[k]:+.3f} (p={m.pvalues[k]:.4f}) | hands {len(idx)} patients {npat}")

P("\n-- DaT x domain interaction within task (same hands; composites z-scored; tests whether the DaT slope differs between domains) --")
for task in ["hm","ft"]:
    for g1,g2 in [("Variability_CV","Speed"),("Variability_SD","Speed"),("Variability_CV","Variability_SD")]:
        a=COMP[(task,g1)]; b=COMP[(task,g2)]; idx=a.index.intersection(b.index)
        L=pd.concat([off.loc[idx,[PID,DAT,"Age"]].assign(comp=z(a.loc[idx]),task=g1),off.loc[idx,[PID,DAT,"Age"]].assign(comp=z(b.loc[idx]),task=g2)])
        m,n,npat=cl_ols(L,"comp",extra=f" + C(task,Treatment('{g2}')) + dat_z:C(task,Treatment('{g2}'))")
        k=[c for c in m.params.index if "dat_z:" in c][0]
        P(f"{task.upper()} {g1:15s} vs {g2:15s}: slope({g2}) {m.params['dat_z']:+.3f} | difference {m.params[k]:+.3f} (p={m.pvalues[k]:.4f}) | hands {len(idx)} patients {npat}")
P("\n"+"="*90+"\n2) STATE AXIS (Dataset 2 levodopa, Dataset 3 DBS; hand opening; patient level)\n"+"="*90)
def load(e,b,idc):
    E=pd.read_csv(f"{CA}/{e}",index_col=idc); B=pd.read_csv(f"{CA}/{b}",index_col=idc)
    for d in (E,B): d.columns=d.columns.str.lower()
    B=B[~B.index.duplicated()]; E=E[~E.index.duplicated()]; ix=E.index.intersection(B.index); return E.loc[ix,FEATS],B.loc[ix,FEATS]
LE,LB=load("medication_raw_effect_hand_opening.csv","medication_baseline_hand_opening.csv","Patient_ID")
DE,DB=load("all_patients_raw_dbs_effect_Bilateral_Average.csv","all_patients_baseline_values_Bilateral_Average.csv","PatientID")
P("levodopa patients:",len(LE),"| DBS patients:",len(DE))
SG=pd.Series({f:-worse(f) for f in FEATS})                      # improvement sign: + = better
def summarise(E,B,tag):
    pct=E/B.abs()*100*SG; imp=E*SG
    out=pd.DataFrame({f"{tag}_median_pct":pct.median(),f"{tag}_q25":pct.quantile(.25),f"{tag}_q75":pct.quantile(.75),f"{tag}_dz":imp.mean()/imp.std(),
                      f"{tag}_wilcoxon_p":[wilcoxon(E[f].dropna()).pvalue for f in FEATS],f"{tag}_n":E.notna().sum()})
    out[f"{tag}_q"]=fdr(out[f"{tag}_wilcoxon_p"].values); return out,pct
SL,PL=summarise(LE,LB,"levo"); SD_,PD_=summarise(DE,DB,"dbs")
T=pd.concat([SL,SD_],axis=1); T.insert(0,"group",[G_OF[f] for f in T.index])
tr=res[(res.subset=="all")&(res.task=="hm")].set_index("feature"); T["trait_beta_hm"]=tr.beta; T["trait_q_hm"]=tr.q
T.round(4).to_csv(OUT+"/state_axis_feature_level.csv")
P(T[["group","trait_beta_hm","levo_median_pct","levo_dz","levo_q","dbs_median_pct","dbs_dz","dbs_q"]].sort_values(["group"]).round(3).to_string())
def conc(a,b): return pearsonr(a,b)[0],spearmanr(a,b)[0]
P("\ncross-feature concordance levodopa vs DBS (23 features):")
for nm,a,b in [("signed median % change",T.levo_median_pct,T.dbs_median_pct),("absolute median % change",T.levo_median_pct.abs(),T.dbs_median_pct.abs()),("signed dz",T.levo_dz,T.dbs_dz),("absolute dz",T.levo_dz.abs(),T.dbs_dz.abs())]:
    r,rho=conc(a,b); P(f"  {nm:26s} Pearson r={r:+.3f}  Spearman rho={rho:+.3f}")
bs=[]
for _ in range(4000):
    a=PL.iloc[rng.integers(0,len(PL),len(PL))].median(); b=PD_.iloc[rng.integers(0,len(PD_),len(PD_))].median()
    bs.append((pearsonr(a,b)[0],pearsonr(a.abs(),b.abs())[0]))
bs=np.array(bs); lo,hi=np.percentile(bs[:,0],[2.5,97.5]); lo2,hi2=np.percentile(bs[:,1],[2.5,97.5])
P(f"  patient-bootstrap 95 percent CI (4000 resamples): signed r [{lo:.2f}, {hi:.2f}] | absolute r [{lo2:.2f}, {hi2:.2f}]")
gs=T.groupby("group").agg(n=("levo_dz","size"),trait_abs_beta=("trait_beta_hm",lambda x:x.abs().mean()),levo_abs_pct=("levo_median_pct",lambda x:x.abs().mean()),dbs_abs_pct=("dbs_median_pct",lambda x:x.abs().mean()),levo_dz=("levo_dz","mean"),dbs_dz=("dbs_dz","mean"),levo_sig=("levo_q",lambda x:(x<.05).sum()),dbs_sig=("dbs_q",lambda x:(x<.05).sum())).round(3)
P("\nby feature group (dz>0 = improvement; pct = |median % change|):"); P(gs.to_string()); gs.to_csv(OUT+"/state_axis_group_summary.csv")
P("\ntrait (|beta| HM) vs therapy response across 23 features:")
for nm,s in [("levodopa |pct|",T.levo_median_pct.abs()),("DBS |pct|",T.dbs_median_pct.abs()),("mean of both |pct| (manuscript state axis)",(T.levo_median_pct.abs()+T.dbs_median_pct.abs())/2),("levodopa |dz|",T.levo_dz.abs()),("DBS |dz|",T.dbs_dz.abs())]:
    r,rho=conc(T.trait_beta_hm.abs(),s); P(f"  {nm:42s} Pearson r={r:+.3f}  Spearman rho={rho:+.3f}")

P("\n"+"="*90+"\n3) WITHIN-PATIENT (Dataset 1 patients with OFF and ON recordings)\n"+"="*90)
key=[PID,"Hand_Performed"]; o=off.set_index(key); n_=on.set_index(key); ix=o.index.intersection(n_.index); o=o.loc[ix]; n_=n_.loc[ix]
pon=o.reset_index().groupby(PID).first()
P("patients with paired OFF/ON:",pon.shape[0],"| hands",len(ix),"| diagnoses",pon.Diagnose.value_counts().to_dict())
wrows=[]
for label,mask in [("all_paired",pd.Series(True,index=ix)),("PD_only",o.Diagnose=="PD")]:
    for task in ["ft","hm"]:
        for f in FEATS:
            c=f"{task}_{f}"; d=(n_.loc[mask.values,c]-o.loc[mask.values,c]); pc=d/o.loc[mask.values,c].abs()*100
            dp=(d*SG[f]).groupby(level=0).mean().dropna(); pp=(pc*SG[f]).groupby(level=0).mean().dropna()
            wrows.append(dict(subset=label,task=task,feature=f,group=G_OF[f],median_pct=pp.median(),dz=dp.mean()/dp.std(),p=wilcoxon(dp).pvalue if len(dp)>5 else np.nan,n_patients=len(dp)))
W=pd.DataFrame(wrows); W["q"]=np.nan
for k,g in W.groupby(["subset","task"]): W.loc[g.index,"q"]=fdr(g.p.values)
W.round(4).to_csv(OUT+"/within_patient_levodopa_feature_level.csv",index=False)
ws=W.groupby(["subset","task","group"]).agg(n=("dz","size"),abs_pct=("median_pct",lambda x:x.abs().mean()),mean_dz=("dz","mean"),n_sig=("q",lambda x:(x<.05).sum()),n_patients=("n_patients","max")).round(3)
P(ws.to_string()); ws.to_csv(OUT+"/within_patient_group_summary.csv")
wh=W[(W.subset=="all_paired")&(W.task=="hm")].set_index("feature")
for nm,a,b in [("median % (signed)",wh.median_pct,T.levo_median_pct),("dz (signed)",wh.dz,T.levo_dz)]:
    r,rho=conc(a.loc[FEATS],b.loc[FEATS]); P(f"concordance Dataset-1 within-patient levodopa response vs Dataset 2 (HM, 23 features), {nm}: r={r:+.3f} rho={rho:+.3f}")
r,rho=conc(T.trait_beta_hm.abs(),wh.loc[FEATS].dz.abs()); P(f"same-cohort plane: |trait beta| (HM, n=32) vs |levodopa dz| within Dataset 1: r={r:+.3f} rho={rho:+.3f}")
P("\n-- trait stability: composite-DaT slope in OFF vs ON, same hands (composite z-scored on OFF) --")
srows=[]
for task in ["hm","ft"]:
    for g in ["Variability_CV","Variability_SD","Speed"]:
        cols=[f"{task}_{f}" for f in GROUPS[g]]; A=o[cols].dropna(); Bn=n_.loc[A.index,cols].dropna(); A=A.loc[Bn.index]
        Xo=A.copy(); Xn=Bn.copy()
        for c in cols:
            w=worse(c.split("_",1)[1]); mu,sd=(A[c]*w).mean(),(A[c]*w).std(); Xo[c]=(A[c]*w-mu)/sd; Xn[c]=(Bn[c]*w-mu)/sd
        U,S,Vt=np.linalg.svd(Xo.values,full_matrices=False); v=Vt[0]; v=-v if v.mean()<0 else v
        so=Xo.values@v; sn=Xn.values@v; sc=so.std(ddof=1)
        base=o.loc[A.index,[DAT,"Age"]].reset_index()
        L=pd.concat([base.assign(comp=so/sc,med="off"),base.assign(comp=sn/sc,med="on")]); L["dat_z"]=z(L[DAT]); L["Age_z"]=z(L["Age"])
        m=smf.ols("comp ~ dat_z*C(med,Treatment('off')) + Age_z",L).fit(cov_type="cluster",cov_kwds={"groups":L[PID]})
        ki=[c for c in m.params.index if "dat_z:" in c][0]; km=[c for c in m.params.index if c.startswith("C(med") ][0]
        srows.append(dict(task=task,group=g,slope_off=m.params["dat_z"],p_off=m.pvalues["dat_z"],slope_on=m.params["dat_z"]+m.params[ki],p_interaction=m.pvalues[ki],med_shift_sd=m.params[km],p_med=m.pvalues[km],hands=len(A),patients=L[PID].nunique()))
S3=pd.DataFrame(srows).round(4); P(S3.to_string(index=False)); S3.to_csv(OUT+"/within_patient_trait_stability.csv",index=False)
