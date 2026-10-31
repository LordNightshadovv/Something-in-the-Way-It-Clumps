"""Read an original source record, e.g. python locate_original.py C01 G005.
Prints the original record, not the extracted copy. No writes.
"""
from pathlib import Path
import json,sys
import pyarrow.parquet as pq
O=Path(__file__).resolve().parent
case=json.loads((O/'cases'/f'{sys.argv[1]}.json').read_text())
s=next(x for x in case['sources'] if x['label']==sys.argv[2]);r=s['raw'];p=Path(r['_file'])
print('Source:',s['survey'],s['source_id']);print('Original file:',p)
if '_physical_line' in r:
 with p.open() as h:
  header=None
  for number,line in enumerate(h,1):
   if header is None and line.startswith('|'):header=line
   if number==r['_physical_line']:
    bars=[i for i,c in enumerate(header) if c=='|'];names=[header[a+1:b].strip() for a,b in zip(bars,bars[1:])]
    spans=[(0,bars[1])]+[(bars[i]+1,bars[i+1]) for i in range(1,len(bars)-1)]
    values={n:line[a:b].strip() for n,(a,b) in zip(names,spans)}
    assert values['designation']==s['source_id']
    print('Physical text line:',number);print(json.dumps(values,indent=2));break
else:
 pf=pq.ParquetFile(p);offset=r['_data_row_1based']-1
 for i in range(pf.num_row_groups):
  n=pf.metadata.row_group(i).num_rows
  if offset<n:
   values=pf.read_row_group(i).slice(offset,1).to_pylist()[0]
   assert str(values['sourceID'])==s['source_id']
   print('Data record (1-based):',r['_data_row_1based']);print(json.dumps(values,indent=2,default=str));break
  offset-=n
