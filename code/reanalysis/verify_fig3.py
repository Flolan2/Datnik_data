import warnings; warnings.filterwarnings("ignore")
import os, pandas as pd, numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
import statsmodels.formula.api as smf
R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CA=R+"/data/intervention_cohorts"; OD=R+"/data/aggregated"   # repository root
NAME={'meanamplitude':'MeanAmplitude','stdamplitude':'StdAmplitude','meanspeed':'MeanSpeed','stdspeed':'StdSpeed','meanrmsvelocity':'MeanRMSVelocity','stdrmsvelocity':'StdRMSVelocity','meanopeningspeed':'MeanOpeningSpeed','stdopeningspeed':'StdOpeningSpeed','meanclosingspeed':'MeanClosingSpeed','stdclosingspeed':'StdClosingSpeed','meancycleduration':'MeanCycleDuration','stdcycleduration':'StdCycleDuration','rangecycleduration':'RangeCycleDuration','rate':'Rate','frequency':'Frequency','amplitudedecay':'AmplitudeDecay','velocitydecay':'VelocityDecay','ratedecay':'RateDecay','cvamplitude':'CV_Amplitude','cvcycleduration':'CV_CycleDuration','cvspeed':'CV_Speed','cvrmsvelocity':'CV_RMSVelocity','cvopeningspeed':'CV_OpeningSpeed','cvclosingspeed':'CV_ClosingSpeed'}
LOWER_WORSE=['MeanAmplitude','MeanSpeed','MeanRMSVelocity','MeanOpeningSpeed','MeanClosingSpeed','Rate','Frequency','AmplitudeDecay','VelocityDecay','RateDecay']
tr=pd.read_csv(OD+"/all_raw_bivariate_results.csv",sep=';',decimal='.')
tr[['P','B']]=tr['Kinematic_Variable'].str.split('_',n=1,expand=True)
hm=tr[tr.P=='hm'].copy(); hm['Feature']=hm.B.map(NAME)
trait=hm.groupby('Feature')['r'].mean().rename('Trait_Link').to_frame()
de=pd.read_csv(CA+"/all_patients_raw_dbs_effect_Bilateral_Average.csv",index_col="PatientID")
db=pd.read_csv(CA+"/all_patients_baseline_values_Bilateral_Average.csv",index_col="PatientID")
le=pd.read_csv(CA+"/medication_raw_effect_hand_opening.csv",index_col="Patient_ID")
lb=pd.read_csv(CA+"/medication_baseline_hand_opening.csv",index_col="Patient_ID")
for d in [de,db,le,lb]: d.columns=d.columns.str.lower().map(NAME)
common=trait.index.intersection(de.columns).intersection(le.columns)
dn=(de[common]/db[common].abs()*100); ln=(le[common]/lb[common].abs()*100)
dc=trait.loc[common].copy(); dc['Mean_Response']=(dn.median().abs()+ln.median().abs())/2; dc['Abs_Trait']=dc.Trait_Link.abs()
Z=StandardScaler().fit_transform(dc[['Abs_Trait','Mean_Response']].values)
g=GaussianMixture(n_components=3,covariance_type='full',random_state=42); cl=g.fit_predict(Z)
cen=pd.DataFrame(StandardScaler().fit(dc[['Abs_Trait','Mean_Response']].values).inverse_transform(g.means_),columns=['Abs_Trait','Mean_Response'])
ti=cen.Abs_Trait.idxmax(); si=cen.Mean_Response.idxmax()
trait_feats=dc.index[cl==ti].tolist(); state_feats=dc.index[cl==si].tolist()
print("TRAIT features (%d): %s"%(len(trait_feats),trait_feats))
print("STATE features (%d): %s"%(len(state_feats),state_feats))
# composites on DaTscan cohort OFF
tg=pd.read_csv(R+"/data/final_merged_data.csv",sep=';',decimal='.')
off=tg[tg['Medication Condition'].astype(str).str.lower().str.strip()=='off'].copy()
def mat(feats):
    M=pd.DataFrame(index=off.index); cols=[]
    for f in feats:
        rb=[k for k,v in NAME.items() if v==f][0]; c="hm_"+rb
        if c in off.columns:
            M[f]=off[c]*(-1 if f in LOWER_WORSE else 1); cols.append(f)
    return M[cols]
def pca1(M):
    X=SimpleImputer(strategy='median').fit_transform(M); X=StandardScaler().fit_transform(X)
    p=PCA(n_components=1); s=p.fit_transform(X).flatten()
    if np.mean(p.components_[0])<0: s=-s
    return s, p.explained_variance_ratio_[0]*100
ts,tv=pca1(mat(trait_feats)); ss,sv=pca1(mat(state_feats))
print("Trait PC1 var explained: %.1f%% | State PC1: %.1f%%"%(tv,sv))
off=off.assign(Trait_Score=ts,State_Score=ss)
# cluster-robust correlation of each composite with putamen DaT (age-adjusted)
def clr(d,score):
    d=d[[score,'Contralateral_Putamen_Z','Age','Patient ID']].dropna().copy()
    for c in [score,'Contralateral_Putamen_Z','Age']:
        s=d[c].std(); d[c+'_z']=(d[c]-d[c].mean())/s
    m=smf.ols(f'{score}_z ~ Contralateral_Putamen_Z_z + Age_z',d).fit(cov_type='cluster',cov_kwds={'groups':d['Patient ID']})
    return m.params['Contralateral_Putamen_Z_z'], m.pvalues['Contralateral_Putamen_Z_z'], len(d)
for sc in ['Trait_Score','State_Score']:
    b,p,n=clr(off,sc); print(f"{sc} vs putamen DaT (age-adj, cluster-robust): beta={b:.3f}, p={p:.4f}, n={n}")
