"""Paper figure sets with final primary labels and eligibility for A--D."""
from pathlib import Path
import sys,json,runpy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import source_overlay as so
HERE=Path(__file__).resolve().parent
native=pd.read_parquet(so.RUN/'outputs/native_classifications.parquet')
rows=[]
for r in native[native.survey.eq('GLIMPSE I') & native.p1_eligible & ~native.metadata_conflict].to_dict('records'):
 m=json.loads(r['branch_json'])['P1']['measurements']
 rows.append(dict(source_id=r['source_id'],native_label=r['label'],xI=m['c45_58'],yI=m['c36_45'],xII=m['c45_80'],yII=m['c36_58']))
p1=pd.DataFrame(rows)
for cell in 'ABCD':
 sys.argv=['plot_rules.py','--sources','--cell',cell]
 runpy.run_path(str(HERE/'plot_rules.py'),run_name='__main__')
 ledger=pd.read_parquet(so.RUN/f'outputs/cell_{cell}_detection_labels.parquet',columns=['survey','source_id','entity_id','label','count_eligible'])
 d=p1.merge(ledger[ledger.survey.eq('GLIMPSE I')],on='source_id',validate='one_to_one')
 d=d[d.count_eligible & ~d.label.str.contains('conflict|discordant|disagreement|withheld|invalid',regex=True)].copy()
 assert d.entity_id.is_unique
 fig,axs=plt.subplots(1,2,figsize=(12,5.5))
 x=np.linspace(-.3,3,400);y=np.linspace(-.3,3,400);X,Y=np.meshgrid(x,y)
 axs[0].pcolormesh(x,y,(X>.7)&(Y>.7),cmap=ListedColormap(['#f2f3f5','#f7dfcd']),shading='auto',rasterized=True)
 axs[0].axvline(.7,color='#805c42',ls='--',lw=1);axs[0].axhline(.7,color='#805c42',ls='--',lw=1)
 axs[0].set(xlim=(-.3,3),ylim=(-.3,3),xlabel='[4.5] - [5.8] (mag)',ylabel='[3.6] - [4.5] (mag)',title='Phase 1: Class I color conditions')
 so.scatter(axs[0],d,'xI','yI','05_g09_phase1_I')
 x=np.linspace(-.3,4,400);y=np.linspace(-.3,4,400);X,Y=np.meshgrid(x,y)
 axs[1].pcolormesh(x,y,(X>.5)&(Y>.35)&(Y<=3.5*(X-.5)+.5),cmap=ListedColormap(['#f2f3f5','#d4e8f2']),shading='auto',rasterized=True)
 axs[1].axvline(.5,color='#537180',ls='--',lw=1);axs[1].axhline(.35,color='#537180',ls='--',lw=1);axs[1].plot(x,3.5*(x-.5)+.5,color='#537180',lw=1)
 axs[1].set(xlim=(-.3,4),ylim=(-.3,4),xlabel='[4.5] - [8.0] (mag)',ylabel='[3.6] - [5.8] (mag)',title='Phase 1: Class II zero-error envelope')
 so.scatter(axs[1],d,'xII','yII','05_g09_phase1_II')
 for ax in axs:
  for t in list(ax.texts):t.remove()
  ax.grid(alpha=.12)
 fig.suptitle('Configuration '+cell,fontsize=10,color='#555555');fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(so.OUT/f'05_g09_phase1.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)
 (so.OUT/'counts.json').write_text(json.dumps(so.STATS,indent=2)+'\n')
 print('Finished',cell,flush=True)
