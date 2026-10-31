from pathlib import Path
import pandas as pd
RUN=Path(__file__).resolve().parents[1]; O=RUN/'four_way'
rows=[]
for cell in 'ABCD':
 d=pd.read_parquet(O/f'cell_{cell}_triplets.parquet')
 d['brightness_bin']=pd.cut(d.glimpse_mag36,[-float('inf'),10,13,16,float('inf')],labels=['<=10','10-13','13-16','>16']).astype('string').fillna('missing')
 for src,dst in [('glimpse_density36','crowding_bin'),('glimpse_sky36','background_bin')]:
  q=d[src].quantile([1/3,2/3]).to_list();d[dst]=pd.cut(d[src],[-float('inf'),*q,float('inf')],labels=['low','mid','high'],duplicates='drop').astype('string').fillna('missing')
 d['available_bands']=(d.glimpse_mag36.notna().astype(int)+2*d.glimpse_mag45.notna().astype(int)).map({0:'neither',1:'3.6_only',2:'4.5_only',3:'both'})
 for dim in ['brightness_bin','crowding_bin','background_bin','available_bands','proxy_assessment_status']:
  if dim=='proxy_assessment_status' and cell in 'AC':continue
  for val,n in d[dim].fillna('missing').astype(str).value_counts(dropna=False).items():rows.append({'cell':cell,'stratification':dim,'stratum':val,'accepted_triplets':int(n),'cell_total':len(d),'fraction_of_cell':n/len(d)})
pd.DataFrame(rows).to_csv(O/'accepted_triplet_stratification.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
