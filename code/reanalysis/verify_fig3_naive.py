import warnings; warnings.filterwarnings("ignore")
import os, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import statsmodels.formula.api as smf
R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
off=pd.read_csv(R+"/data/final_merged_data.csv",sep=';',decimal='.')
off=off[off['Medication Condition'].astype(str).str.lower().str.strip()=='off'].copy()
TARGET='Contralateral_Putamen_Z'

def domain(b):
    b=b.lower()
    if any(k in b for k in ['cv','std','range','decay','regularity']): return 'Variability'
    if 'amplitude' in b: return 'Amplitude'
    if any(k in b for k in ['speed','velocity','rate','duration','frequency']): return 'Speed'
    return 'Other'
# higher value = better (Parkinsonian = lower) -> flip so higher composite = worse
HIGHER_BETTER_KEYS=['mean','rate','frequency']  # mean speed/amp/velocity, rate; decay handled as variability
def flip(base):
    b=base.lower(); d=domain(base)
    if d in ('Speed','Amplitude'): return True   # higher speed/amp = better -> flip
    return False                                  # variability higher = worse -> keep

def composite(task_prefix, dom):
    cols=[c for c in off.columns if c.startswith(task_prefix+"_") and domain(c.split("_",1)[1])==dom]
    M=pd.DataFrame(index=off.index)
    for c in cols:
        base=c.split("_",1)[1]
        M[c]=off[c]*(-1 if flip(base) else 1)
    if M.shape[1]<2: return None,cols,np.nan
    X=SimpleImputer(strategy='median').fit_transform(M); X=StandardScaler().fit_transform(X)
    p=PCA(n_components=1); s=p.fit_transform(X).flatten()
    if np.mean(p.components_[0])<0: s=-s
    return s, cols, p.explained_variance_ratio_[0]*100

def clr(score_name, scores):
    d=off[[TARGET,'Age','Patient ID']].copy(); d['SC']=scores
    d=d.dropna()
    for c in ['SC',TARGET,'Age']:
        sd=d[c].std(); d[c+'_z']=(d[c]-d[c].mean())/sd
    m=smf.ols(f"SC_z ~ {TARGET}_z + Age_z",d).fit(cov_type='cluster',cov_kwds={'groups':d['Patient ID']})
    return m.params[TARGET+'_z'], m.pvalues[TARGET+'_z'], len(d)

print("="*70)
print("DOPAMINE-NAIVE composites: features chosen by DOMAIN ONLY (no DaT)")
print("="*70)
for task in ['hm','ft']:
    print(f"\n--- {task.upper()} task ---")
    for dom in ['Variability','Speed','Amplitude']:
        out=composite(task,dom)
        if out[0] is None: print(f"  {dom:12s}: <2 features, skipped"); continue
        s,cols,ev=out; b,p,n=clr(dom,s)
        print(f"  {dom:12s}: {len(cols):2d} feats, PC1 {ev:4.1f}% var | composite vs putamen DaT: beta={b:+.3f}, p={p:.4f}, n={n}")

# both tasks combined variability composite
def composite_cols(colset):
    M=pd.DataFrame(index=off.index)
    for c in colset:
        base=c.split("_",1)[1]; M[c]=off[c]*(-1 if flip(base) else 1)
    X=SimpleImputer(strategy='median').fit_transform(M); X=StandardScaler().fit_transform(X)
    p=PCA(n_components=1); s=p.fit_transform(X).flatten()
    if np.mean(p.components_[0])<0: s=-s
    return s,p.explained_variance_ratio_[0]*100
allvar=[c for c in off.columns if c.split("_")[0] in ('ft','hm') and domain(c.split("_",1)[1])=='Variability']
allspeed=[c for c in off.columns if c.split("_")[0] in ('ft','hm') and domain(c.split("_",1)[1])=='Speed']
sv,ev=composite_cols(allvar); b,p,n=clr('allvar',sv)
print(f"\nBOTH-TASK Variability composite ({len(allvar)} feats, PC1 {ev:.1f}%): beta={b:+.3f}, p={p:.4f}, n={n}")
ss,es=composite_cols(allspeed); b2,p2,n2=clr('allspeed',ss)
print(f"BOTH-TASK Speed composite      ({len(allspeed)} feats, PC1 {es:.1f}%): beta={b2:+.3f}, p={p2:.4f}, n={n2}")

# Permutation: is the variability composite special vs random same-size composites?
rng=np.random.default_rng(42)
allk=[c for c in off.columns if c.split("_")[0] in ('ft','hm')]
k=len(allvar); obs=abs(b)
perm=[]
for _ in range(2000):
    cols=list(rng.choice(allk,size=k,replace=False))
    try:
        s,_=composite_cols(cols); bb,_,_=clr('x',s); perm.append(abs(bb))
    except: pass
perm=np.array(perm); pval=(np.sum(perm>=obs)+1)/(len(perm)+1)
print(f"\nPermutation: variability |beta|={obs:.3f} vs {len(perm)} random {k}-feature composites")
print(f"  random |beta| mean={perm.mean():.3f}, 95th pct={np.percentile(perm,95):.3f}, p={pval:.3f}")

print("\n" + "="*70)
print("CLEANER specificity test: matched-size composites (k=8), HM task")
print("="*70)
hm_all=[c for c in off.columns if c.startswith('hm_')]
hm_var=[c for c in hm_all if domain(c.split("_",1)[1])=='Variability']
hm_spd=[c for c in hm_all if domain(c.split("_",1)[1])=='Speed']
print(f"HM pool: {len(hm_all)} total, {len(hm_var)} variability, {len(hm_spd)} speed")
rng=np.random.default_rng(7)
def betadist(pool,k,reps=1500):
    out=[]
    for _ in range(reps):
        cols=list(rng.choice(pool,size=min(k,len(pool)),replace=False))
        try:
            s,_=composite_cols(cols); b,_,_=clr('x',s); out.append(abs(b))
        except: pass
    return np.array(out)
k=6
bv=betadist(hm_var,k); bs=betadist(hm_spd,k); ba=betadist(hm_all,k)
print(f"\nMatched k={k} composites, |beta| vs putamen DaT (mean [5th,95th pct]):")
print(f"  HM VARIABILITY-only: {bv.mean():.3f} [{np.percentile(bv,5):.3f}, {np.percentile(bv,95):.3f}]")
print(f"  HM SPEED-only:       {bs.mean():.3f} [{np.percentile(bs,5):.3f}, {np.percentile(bs,95):.3f}]")
print(f"  HM RANDOM mix:       {ba.mean():.3f} [{np.percentile(ba,5):.3f}, {np.percentile(ba,95):.3f}]")
print(f"  P(variability > speed) for matched random draws: {np.mean(bv> np.median(bs)):.2f}")
