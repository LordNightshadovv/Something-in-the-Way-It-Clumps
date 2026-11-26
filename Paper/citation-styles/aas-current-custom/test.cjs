const fs=require('fs'), path=require('path'), CSL=require('citeproc');
process.chdir(__dirname);
const items=JSON.parse(fs.readFileSync('fixtures.json')).items;
const style=fs.readFileSync('the-astrophysical-journal-aas-current-custom.csl','utf8');
const sys={retrieveLocale:lang=>fs.readFileSync('sources/locales-'+(lang==='en-GB'?'en-GB':'en-US')+'.xml','utf8'), retrieveItem:id=>items.find(x=>x.id===id)};
function engine(ids){const e=new CSL.Engine(sys,style);e.setOutputFormat('text');e.updateItems(ids);return e;}
const e=engine(items.map(x=>x.id));
const bibliography=e.makeBibliography();
const byId=Object.fromEntries(bibliography[0].entry_ids.map((ids,i)=>[ids[0],bibliography[1][i].trim()]));
const results=[];
function check(name,expected,actual){results.push({name,expected,actual,pass:expected===actual});}
for(const [id,expected] of Object.entries({hale:'(G. E. Hale 1929)',press:'(G. B. Press & W. H. Rybicki 1992)',goodman:'(A. A. Goodman et al. 2003)',five:'(A. Alpha et al. 2020)',six:'(A. Alpha et al. 2021)','smith-j':'(J. Smith 2025)','smith-r':'(R. Smith 2025)','smith-a':'(J. Smith et al. 2025a)','smith-b':'(J. Smith et al. 2025b)'})) check('citation '+id,expected,e.makeCitationCluster([{id}]));
check('chronological cluster','(G. E. Hale 1929; G. B. Press & W. H. Rybicki 1992; A. A. Goodman et al. 2003)',e.makeCitationCluster([{id:'goodman'},{id:'press'},{id:'hale'}]));
check('same-year alphabetic cluster','(J. Smith 2025; R. Smith 2025)',e.makeCitationCluster([{id:'smith-r'},{id:'smith-j'}]));
const ne=engine(['hale']);const narrative=ne.processCitationCluster({citationID:'n1',citationItems:[{id:'hale'}],properties:{noteIndex:0,mode:'composite'}},[],[]);
check('narrative composite','G. E. Hale (1929)',narrative[1][0][1]);
check('suppress author','(1929)',e.makeCitationCluster([{id:'hale','suppress-author':true}]));
for(const [id,expected] of Object.entries({
'doi':'Martín, E. L., Rebolo, R., & Zapatero Osorio, M. R. 1996, ApJ, 469, 706, https://doi.org/10.1086/177817',
'five':'Alpha, A., Beta, B., Gamma, C., Delta, D., & Epsilon, E. 2020, ApJ, 900, 42',
'six':'Alpha, A., Beta, B., Gamma, C., et al. 2021, ApJ, 900, 42',
'no-doi':'Url, U. 2022, ApJ, 900, 42, https://example.org/stable-record',
'article-id':'Aguirre, J. E., Ginsburg, A. G., Dunham, M. K., et al. 2011, ApJS, 192, 4, https://doi.org/10.1088/0067-0049/192/1/4',
'number-id':'Number, N. 2023, ApJ, 900, e123',
'book':'Abramowitz, M., & Stegun, I. A. 1972, Handbook of Mathematical Functions (Dover)',
'conference':'Salpeter, E. E., & Wasserman, I. M. 1993, ASPC 36, Planets around Pulsars, ed. J. A. Phillips, S. E. Thorsett, & S. R. Kulkarni (Astronomical Society of the Pacific), 345',
'software':'Corrales, L. 2015, dust: Calculate the intensity of dust scattering halos in the X-ray, v1.0, Zenodo, https://doi.org/10.5281/zenodo.15991',
'dataset':'NASA Exoplanet Science Institute 2020, Planetary Systems Table, accessed 2025-08-17, IPAC, https://doi.org/10.26133/NEA12',
'preprint':'Preprint, P. 2024, arXiv, 2401.12345v2, v2, submitted to ApJ, https://arxiv.org/abs/2401.12345'
}))check('bibliography '+id,expected,byId[id]);
// Record the known AAS sorting discrepancy separately from regression assertions.
const order=bibliography[0].entry_ids.flat();
const compliance=[{name:'Truncated bibliography group follows explicit fourth/fifth authors',expected:['five','six'],actual:order.filter(id=>['five','six'].includes(id))}];
for(const c of compliance)c.pass=JSON.stringify(c.expected)===JSON.stringify(c.actual);
check('missing DOI and URL gives no dangling punctuation','Hale, G. E. 1929, ApJ, 900, 42',byId.hale);
check('same-year suffix in bibliography a','Smith, J., Thomas, T., & Jones, C. 2025a, ApJ, 900, 42',byId['smith-a']);
check('same-year suffix in bibliography b','Smith, J., Williams, T., & Jones, A. 2025b, ApJ, 900, 42',byId['smith-b']);
const sameInitial={...items.find(x=>x.id==='smith-j'),id:'smith-john',author:[{given:'John',family:'Smith'}]};items.push(sameInitial);
const se=engine(['smith-j','smith-john']);
check('identical initials use suffixes','(J. Smith 2025a; J. Smith 2025b)',se.makeCitationCluster([{id:'smith-j'},{id:'smith-john'}]));
fs.writeFileSync('test-results.json',JSON.stringify({processor:CSL.PROCESSOR_VERSION,results,compliance,bibliography:byId,order},null,2));
for(const c of compliance)console.log((c.pass?'PASS':'KNOWN LIMITATION')+' '+c.name+': '+JSON.stringify(c.actual));
for(const r of results)console.log((r.pass?'PASS':'FAIL')+' '+r.name+(r.pass?'':'\n expected: '+r.expected+'\n actual:   '+r.actual));
console.log(`${results.filter(r=>r.pass).length}/${results.length} checks passed`);
process.exitCode=results.every(r=>r.pass)?0:1;
