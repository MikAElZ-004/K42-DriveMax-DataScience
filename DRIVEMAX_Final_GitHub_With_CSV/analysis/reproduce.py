import os,glob,json,hashlib,platform,sys,importlib.metadata as md
from pathlib import Path
if len(sys.argv)!=2:
    raise SystemExit("Usage: python reproduce.py /path/to/original.csv")
raw=str(Path(sys.argv[1]).resolve())
notebook_path=Path(__file__).resolve().parent / "DRIVEMAX_Analysis.ipynb"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.chdir(Path(__file__).resolve().parent); os.environ['MPLBACKEND']='Agg'
from IPython.display import display
n=json.load(open(notebook_path))
for i in range(2, len(n['cells']), 2):
 s=''.join(n['cells'][i]['source'])
 if i==4: s=s.replace('RAW_CSV = "Video_Games_Sales_as_at_22_Dec_2016.csv"',f'RAW_CSV = {raw!r}')
 print('CELL',i,flush=True); exec(compile(s,f'notebook_cell_{i}','exec'))
from pathlib import Path
import joblib
O=Path(OUTPUT_DIR)
for label,search in [('lr',logistic_search),('rf',rf_search)]:
 pd.DataFrame(search.cv_results_).to_csv(O/f'{label}_full_cv.csv',index=False)
 (O/f'{label}_params.json').write_text(json.dumps(search.best_params_,indent=2)); joblib.dump(search.best_estimator_,O/f'{label}_model.joblib')
folds=[]
for i,(tr,va) in enumerate(cv.split(X_train_raw,y_train,train_groups),1):
 folds.append(dict(fold=i,train=len(tr),validation=len(va),train_high=int(y_train.iloc[tr].sum()),validation_high=int(y_train.iloc[va].sum()),overlap=len(set(train_groups.iloc[tr])&set(train_groups.iloc[va]))))
pd.DataFrame(folds).to_csv(O/'fold_audit.csv',index=False)
model_df.to_csv(O/'modeling_dataset.csv',index_label='source_row_index')
parts=pd.DataFrame({'source_row_index':model_df.index,'title_group':groups_all,'sales':sales_all,'partition':'train'}); parts.loc[X_test_raw.index,'partition']='test'; parts['target']=(parts.sales>=threshold).astype(int); parts.to_csv(O/'partitions.csv',index=False)
pred=pd.DataFrame({'source_row_index':X_test_raw.index,'actual':y_test,'sales':test_sales,'title_group':test_groups});
for label,est in [('baseline',baseline),('lr',logistic_search.best_estimator_),('rf',rf_search.best_estimator_)]:
 pred[label+'_pred']=est.predict(X_test_raw);pred[label+'_prob']=est.predict_proba(X_test_raw)[:,1]
pred.to_csv(O/'predictions.csv',index=False)
kw_results['eta_h_sq']=(kw_results.kruskal_h-kw_results.groups_tested+1)/(kw_results.n-kw_results.groups_tested); kw_results.to_csv(O/'kruskal_effects.csv',index=False)
pairwise_results['rank_biserial']=2*pairwise_results.u_statistic/(pairwise_results.n_1*pairwise_results.n_2)-1; pairwise_results.to_csv(O/'pairwise_effects.csv',index=False)
ret=df.assign(retained=df.index.isin(cleaned_df.index));ret.groupby('retained').Global_Sales.agg(['count','mean','median']).to_csv(O/'retention_sales.csv');ret.groupby('Platform').retained.agg(['count','sum','mean']).to_csv(O/'retention_platform.csv');ret.groupby('Genre').retained.agg(['count','sum','mean']).to_csv(O/'retention_genre.csv')
sens=[]
for seed in range(42,52):
 one=cleaned_df.sample(frac=1,random_state=seed).drop_duplicates('Name_Normalized_For_Analysis')
 for col in ['Critic_Score','User_Score']:
  r,p=spearmanr(one[col],one.Global_Sales);sens.append(dict(seed=seed,variable=col,n=len(one),statistic=r,p=p,kind='rho'))
 for col in ['Genre','Platform','Rating','Year_of_Release']:
  temp=one[[col,'Global_Sales']].dropna();g=[v.Global_Sales.values for _,v in temp.groupby(col) if len(v)>=10];h,p=kruskal(*g);k=len(g);nn=sum(map(len,g));sens.append(dict(seed=seed,variable=col,n=nn,statistic=(h-k+1)/(nn-k),p=p,kind='eta_h_sq'))
pd.DataFrame(sens).to_csv(O/'title_sensitivity.csv',index=False)
schema=[]
for col in df.columns:
 v=cleaned_df[col];schema.append(dict(variable=col,raw_dtype=str(df[col].dtype),clean_dtype=str(v.dtype),raw_missing=int(df[col].isna().sum()),clean_missing=int(v.isna().sum()),minimum=v.min() if pd.api.types.is_numeric_dtype(v) else '',maximum=v.max() if pd.api.types.is_numeric_dtype(v) else '',distinct=v.nunique()))
pd.DataFrame(schema).to_csv(O/'schema.csv',index=False)
env={'python':platform.python_version(),'platform':platform.platform(),'source_sha256':hashlib.sha256(open(raw,'rb').read()).hexdigest(),'notebook_sha256':hashlib.sha256(open(notebook_path,'rb').read()).hexdigest(),'packages':{p:md.version(p) for p in ['numpy','pandas','scipy','scikit-learn','statsmodels','matplotlib','joblib']},'unique_titles':int(groups_all.nunique()),'train_titles':int(train_groups.nunique()),'test_titles':int(test_groups.nunique()),'descriptive_titles':int(cleaned_df.Name_Normalized_For_Analysis.nunique()),'repeated_title_records':int(cleaned_df.Name_Normalized_For_Analysis.duplicated(keep=False).sum())}
(O/'environment.json').write_text(json.dumps(env,indent=2));print('DONE',flush=True)

if not audit["Matches manuscript"].all():
    raise SystemExit("Manuscript consistency differs; inspect the audit and software versions.")
