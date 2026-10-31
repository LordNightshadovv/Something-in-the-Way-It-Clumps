const fs=require('fs'),vm=require('vm');
const path='/Users/vold/.codex/visualizations/2026/10/11/01a12a1d-5180-7f52-93a1-1a85e9484fe1/pa-g3-comparison.html';
const code=fs.readFileSync(path,'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
for(const width of [320,736]){
 function element(){return{attrs:{},children:[],style:{},setAttribute(k,v){this.attrs[k]=v},appendChild(n){this.children.push(n)},replaceChildren(){this.children=[]}}}
 const svg=element(),select={value:'G3',addEventListener(event,fn){this[event]=fn}},result={};
 const root={querySelector(q){return q==='svg'?svg:q==='select'?select:result},getBoundingClientRect(){return{width}}};
 const context={document:{getElementById(){return root},createElementNS(){return element()}},window:{addEventListener(){},openai:{setWidgetState(){return Promise.resolve()}}},ResizeObserver:class{observe(){}}};
 vm.runInNewContext(code,context);
 for(const value of ['G3','G1','E0']){select.value=value;select.change();if(!result.textContent.startsWith(value))throw Error('Wrong detail');if(!svg.children.some(c=>c.attrs.transform))throw Error('Missing ellipse');}
}
console.log('Diagram renders and all three controls update in DOM harness at 320/736 px; not a browser layout test.');
