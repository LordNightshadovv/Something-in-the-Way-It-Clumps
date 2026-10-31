const fs=require('fs'),path=require('path'),vm=require('vm');
const root=path.resolve(__dirname,'../../../Reviews/2026-10-20_g3_manual_clump_review');
const code=fs.readFileSync(path.join(root,'review.js'),'utf8');
let cases=0,sources=0;
for(let i=1;i<=16;i++){
  const key='C'+String(i).padStart(2,'0'),html=fs.readFileSync(path.join(root,'cases',key+'.html'),'utf8');
  const payload=html.match(/<script type="application\/json" id="case-data">([\s\S]*?)<\/script>/)[1];
  const data=JSON.parse(payload),elements={};
  function element(){return{innerHTML:'',textContent:'',value:'',checked:false,classList:{add(){},remove(){},toggle(){}},scrollIntoView(){}}}
  for(const m of html.matchAll(/\bid="([^"]+)"/g))elements[m[1]]=element();
  elements['case-data'].textContent=payload;elements.onlyfocus.checked=true;
  const context=vm.createContext({
    document:{getElementById(id){if(!elements[id]&&id.startsWith('row-'))elements[id]=element();if(!elements[id])throw Error('Missing DOM id: '+id);return elements[id]},
      querySelectorAll(){return[]},body:{classList:{toggle(){}}}},
    localStorage:{getItem(){return null},setItem(){}},console
  });
  vm.runInContext(code,context);
  for(const label of data.focus){
    vm.runInContext(`inspectSource(${JSON.stringify(label)})`,context);
    const shown=elements.inspector.innerHTML;
    if(!shown.includes('Reveal saved G3 record')||!shown.includes('Reveal saved cross-survey'))throw Error('Missing gated checks');
    sources++;
  }
  elements.search.value='not-an-existing-source-id';elements.search.oninput();
  if(elements.rows.innerHTML!=='')throw Error('Filter failed');
  elements.search.value='';elements.onlyfocus.checked=false;elements.onlyfocus.onchange();
  if(!elements.rows.innerHTML.includes('row-'+data.sources[0].label))throw Error('Full source table failed');
  cases++;
}
const result={status:'passed',cases,highlighted_inspections:sources,scope:'JavaScript DOM harness; not rendered browser layout QA'};
fs.writeFileSync(path.join(root,'javascript_validation.json'),JSON.stringify(result,null,2));
console.log(result);
