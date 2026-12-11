"""Verify the legacy Appendix A numerical summaries against the supplied data."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('raw_csv',type=Path);p.add_argument('output_dir',type=Path);args=p.parse_args()
out=args.output_dir
raw=pd.read_csv(args.raw_csv);clean=pd.read_csv(out/'DriveMax_Cleaned_Dataset.csv')
agg=clean.groupby('Genre').Global_Sales.agg(['count','mean','median','sum']);agg.to_csv(out/'genre_totals.csv')
a=[]
def check(name,old,actual,tol=0):
 passed=(abs(float(old)-float(actual))<=tol+1e-9) if isinstance(old,(int,float)) else old==actual
 a.append(dict(check=name,legacy_reported=old,recomputed=actual,status='Matched' if passed else 'Difference; current output governs'))
check('Raw records',16719,len(raw));check('Raw fields',16,len(raw.columns));check('Raw minimum year',1980,raw.Year_of_Release.min());check('Raw maximum year',2020,raw.Year_of_Release.max());check('Exact full-row duplicates',0,int(raw.duplicated().sum()));check('Repeated title/platform/year rows',2,int(raw.duplicated(['Name','Platform','Year_of_Release'],keep=False).sum()));check('Raw User_Score null',6704,int(raw.User_Score.isna().sum()));check('Raw User_Score tbd',2425,int(raw.User_Score.eq('tbd').sum()));check('User_Score numeric missing',9129,int(pd.to_numeric(raw.User_Score,errors='coerce').isna().sum()));check('Maximum absolute sales discrepancy',.02,(raw[['NA_Sales','EU_Sales','JP_Sales','Other_Sales']].sum(axis=1)-raw.Global_Sales).abs().max(),.000001)
rawmiss=[2,0,269,2,54,0,0,0,0,0,8582,8582,6704,9129,6623,6769];cleanmiss=[0]*14+[4,68]
for col,rv,cv in zip(raw.columns,rawmiss,cleanmiss):check('Raw missing '+col,rv,int(raw[col].isna().sum()));check('Clean missing '+col,cv,int(clean[col].isna().sum()))
x=raw.copy();x.User_Score=pd.to_numeric(x.User_Score,errors='coerce')
for col,remaining in zip(['Name','Genre','Year_of_Release','Publisher','Critic_Score','User_Score'],[16717,16717,16448,16416,7982,6893]):x=x.dropna(subset=[col]);check('Cleaning after '+col,remaining,len(x))
check('Cleaned records',6893,len(clean));check('Unique normalized titles',4427,clean.Name.str.lower().str.strip().str.replace(r'\s+',' ',regex=True).nunique());check('Platforms',17,clean.Platform.nunique());check('Genres',12,clean.Genre.nunique());check('Publishers',271,clean.Publisher.nunique());check('Minimum year',1985,clean.Year_of_Release.min());check('Maximum year',2016,clean.Year_of_Release.max())
for name,old,v in [('Mean',.772,clean.Global_Sales.mean()),('Median',.29,clean.Global_Sales.median()),('Q1',.11,clean.Global_Sales.quantile(.25)),('Q3',.75,clean.Global_Sales.quantile(.75)),('Min',.01,clean.Global_Sales.min()),('Max',82.53,clean.Global_Sales.max())]:check('Global_Sales '+name,old,v,.0005)
old_gen={'Action':(1644,.29,1205.65),'Sports':(951,.38,835.62),'Shooter':(868,.34,816.92),'Role-Playing':(715,.26,502.14),'Racing':(586,.27,478.61),'Platform':(403,.35,377.80),'Misc':(386,.38,417.11),'Fighting':(379,.33,250.02),'Simulation':(302,.30,204.25),'Strategy':(277,.09,69.93),'Adventure':(264,.13,81.52),'Puzzle':(118,.14,78.90)}
for name,(n,median,total) in old_gen.items():
 for col,old in [('count',n),('median',median),('sum',total)]:check('Genre '+name+' '+col,old,agg.loc[name,col],.005 if col=='sum' else .00001)
for name,n,med in [('PS2',1140,.39),('X360',861,.41),('PS3',775,.53),('PC',687,.05),('XB',566,.18),('Wii',480,.41),('DS',465,.23),('PSP',390,.23),('GC',348,.21),('PS4',249,.29)]:
 g=clean[clean.Platform==name].Global_Sales;check('Platform '+name+' count',n,len(g));check('Platform '+name+' median',med,g.median(),.005)
# Verify source bins using actual exported CSV plus recalculation of median groups.
for field,bins,old,n in [('Critic_Score',[0,20,40,60,80,101],[.085,.11,.18,.26,.7],8),('User_Score',[0,2,4,6,8,11],[.095,.14,.22,.28,.38],28)]:
 g=clean.groupby(pd.cut(clean[field],bins,right=False),observed=True).Global_Sales.agg(['median','count']);check(field+' lowest group count',n,g.iloc[0]['count']);check(field+' grouped count total',6893,g['count'].sum());
 for i,v in enumerate(old):check(field+' median group '+str(i+1),v,g.iloc[i]['median'],.00001)
legacy=pd.DataFrame(a);legacy['interpretation']='';legacy.loc[legacy.check=='Repeated title/platform/year rows','interpretation']='Two missing-Name GEN rows plus two complete-key Madden NFL 13 PS3 rows; missing-name rows removed by first filter.';legacy.to_csv(out/'legacy_appendix_a_audit.csv',index=False);print('Legacy audit',legacy.status.value_counts().to_dict());print(legacy[legacy.status!='Matched'].to_string(index=False))
