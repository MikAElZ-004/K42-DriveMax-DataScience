"""Supplementary audit from the reproduced DRIVEMAX outputs; no model refitting."""
import sys
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs')
out=Path(sys.argv[2]) if len(sys.argv)>2 else src
out.mkdir(parents=True,exist_ok=True)
p=pd.read_csv(src/'partitions.csv'); m=pd.read_csv(src/'modeling_dataset.csv'); c=pd.read_csv(src/'DriveMax_Cleaned_Dataset.csv'); pred=pd.read_csv(src/'predictions.csv')
t=p[p.partition=='train'].merge(m,on='source_row_index',validate='one_to_one'); test=p[p.partition=='test'].merge(m,on='source_row_index',validate='one_to_one')
# Preserve the original partition ordering as exported, GroupKFold deterministic in recorded environment.
folds=[]
for k,(a,b) in enumerate(GroupKFold(n_splits=5).split(t,t.target,t.title_group),1):
 folds.append(dict(fold=k,train_rows=len(a),validation_rows=len(b),train_titles=t.iloc[a].title_group.nunique(),validation_titles=t.iloc[b].title_group.nunique(),train_high=int(t.iloc[a].target.sum()),validation_high=int(t.iloc[b].target.sum()),overlap=len(set(t.iloc[a].title_group)&set(t.iloc[b].title_group))))
fold=pd.DataFrame(folds);fold.to_csv(out/'fold_title_audit.csv',index=False)
# Compare counts to original saved fold audit; no guessing if differences.
orig=pd.read_csv(src/'fold_audit.csv');assert (fold[['train_rows','validation_rows','train_high','validation_high','overlap']].to_numpy()==orig[['train','validation','train_high','validation_high','overlap']].to_numpy()).all()
miss=pd.DataFrame([{'partition':n,'rows':len(z),'missing_Rating':int(z.Rating.isna().sum())} for n,z in [('train',t),('test',test)]])
miss.to_csv(out/'rating_partition_audit.csv',index=False)
freq=t.Publisher.value_counts(); freq.rename_axis('Publisher').reset_index(name='train_n').to_csv(out/'publisher_training_frequencies.csv',index=False)
rare=pd.DataFrame([{'train_publishers':len(freq),'publishers_with_one':int((freq==1).sum()),'publishers_below_5':int((freq<5).sum()),'train_rows_below_5':int(freq[freq<5].sum()),'test_unseen_publishers':int((~test.Publisher.isin(freq.index)).sum())}]);rare.to_csv(out/'publisher_audit_summary.csv',index=False)
# Cluster bootstrap: sample normalized title groups with replacement, retaining all member records.
c['title_group']=c.Name.str.lower().str.strip().str.replace(r'\s+',' ',regex=True)
def boot_index(df,rng):
 groups=[np.array(v,dtype=int) for v in df.groupby('title_group',sort=True).indices.values()]
 for _ in range(2000):yield np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
cs=c[['Critic_Score','User_Score','Global_Sales']].to_numpy(); ps=pred[['actual','lr_pred','rf_pred']].to_numpy(); rows=[]
for i,idx in enumerate(boot_index(c,np.random.default_rng(42))):
 a=cs[idx];rows.append((i+1,spearmanr(a[:,0],a[:,2]).statistic,spearmanr(a[:,1],a[:,2]).statistic))
boot=pd.DataFrame(rows,columns=['replicate','critic_rho','user_rho']);boot.to_csv(out/'title_bootstrap_correlations.csv',index=False)
rows=[]
for i,idx in enumerate(boot_index(pred,np.random.default_rng(43))):
 a=ps[idx];l=f1_score(a[:,0],a[:,1],zero_division=0);r=f1_score(a[:,0],a[:,2],zero_division=0);rows.append((i+1,l,r,r-l))
bf=pd.DataFrame(rows,columns=['replicate','lr_f1','rf_f1','rf_minus_lr']);bf.to_csv(out/'title_bootstrap_f1.csv',index=False)
summary=[]
for z in [boot,bf]:
 for col in z.columns[1:]:summary.append({'metric':col,'lower_95':z[col].quantile(.025),'upper_95':z[col].quantile(.975),'replicates':len(z)})
s=pd.DataFrame(summary);s.to_csv(out/'title_bootstrap_summary.csv',index=False)
print(fold.to_string(index=False));print(miss.to_string(index=False));print(rare.to_string(index=False));print(s.to_string(index=False))
