import warnings; warnings.filterwarnings("ignore")
import os, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import t as t_dist, pearsonr
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
df=pd.read_csv(os.path.join(ROOT,"data/final_merged_data.csv"),sep=";",decimal=".")
off=df[df["Medication Condition"].astype(str).str.lower()=="off"].dropna(subset=["Age"]).copy()
TASK=["ft","hm"]; pid="Patient ID"; TARGET="Contralateral_Putamen_Z"
def domain(n):
    n=n.lower()
    if any(x in n for x in ["cv","std","range","regularity","decay"]): return "Variability"
    if "amplitude" in n: return "Amplitude"
    if any(x in n for x in ["speed","velocity","rate","duration","frequency"]): return "Speed"
    return "Other"
def fdr(p):
    p=np.asarray(p,float); n=p.size; q=np.full(n,np.nan)
    o=np.argsort(p); r=p[o]; prev=1.0
    for i in range(n-1,-1,-1):
        v=r[i]*n/(i+1.0); v=min(v,prev); prev=v; q[o[i]]=v
    return q
def partial_r(d,x,y,z):
    d=d[[x,y,z]].dropna(); n=len(d)
    if n<4: return np.nan,np.nan,n
    rxy=d[x].corr(d[y]); rxz=d[x].corr(d[z]); ryz=d[y].corr(d[z])
    den=np.sqrt((1-rxz**2)*(1-ryz**2))
    if den==0: return np.nan,np.nan,n
    r=(rxy-rxz*ryz)/den; dfree=n-3
    tv=r*np.sqrt(dfree/(1-r**2)) if abs(r)<1 else 0
    return float(r),float(2*t_dist.sf(abs(tv),dfree)),n
def cluster_ols(d,feat):
    d=d[[feat,TARGET,"Age",pid]].dropna().copy(); n=len(d); npat=d[pid].nunique()
    if n<6 or npat<4: return np.nan,np.nan,n,npat
    for c in [feat,TARGET,"Age"]:
        s=d[c].std(); d[c+"_z"]=(d[c]-d[c].mean())/s if s>0 else 0.0
    d=d.rename(columns={pid:"grp"})
    m=smf.ols(f"{feat}_z ~ {TARGET}_z + Age_z",d).fit(cov_type="cluster",cov_kwds={"groups":d["grp"]})
    return float(m.params[f"{TARGET}_z"]),float(m.pvalues[f"{TARGET}_z"]),n,npat
rows=[]
for f in [c for c in off.columns if c.split("_")[0] in TASK]:
    r,pr,n=partial_r(off,f,TARGET,"Age")
    b,pc,nn,npat=cluster_ols(off,f)
    rows.append(dict(Task=f.split("_")[0],Feature=f,Domain=domain(f),pooled_r=r,pooled_p=pr,
                     beta=b,cl_p=pc,N=nn,npatients=npat))
res=pd.DataFrame(rows); res["pooled_q"]=np.nan; res["cl_q"]=np.nan
for t,g in res.groupby("Task"):
    res.loc[g.index,"pooled_q"]=fdr(g.pooled_p.values); res.loc[g.index,"cl_q"]=fdr(g.cl_p.values)
res.to_csv(os.path.join(ROOT,"data/aggregated/clusterrobust_vs_pooled_bivariate.csv"),index=False)
print("features with beta:",res.beta.notna().sum(),"/",len(res))
cc=res.dropna(subset=["pooled_r","beta"]); rr,pp=pearsonr(cc.pooled_r,cc.beta)
print(f"concordance pooled_r vs cluster-OLS beta: r={rr:.3f} (n={len(cc)})")
print("sig pooled FDR:",(res.pooled_q<0.05).sum(),"| sig cluster-robust FDR:",(res.cl_q<0.05).sum())
print("\nSignificant (cluster-robust, q<0.05), by |beta|:")
sig=res[res.cl_q<0.05].assign(ab=lambda x:x.beta.abs()).sort_values("ab",ascending=False)
print(sig[["Feature","Domain","beta","cl_p","cl_q","N","npatients"]].to_string(index=False))
print("\nDomain counts among significant:",sig.Domain.value_counts().to_dict())
