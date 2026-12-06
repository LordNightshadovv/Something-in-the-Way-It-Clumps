import nbformat as n, hashlib, base64, textwrap
from pathlib import Path

out = Path("Runs/2026-12-06_fusion_colab")
sha = hashlib.sha256((out / "week11_fusion_inputs.zip").read_bytes()).hexdigest()
c = []


def md(s):
    c.append(n.v4.new_markdown_cell(s))


def code(s):
    c.append(n.v4.new_code_cell(s))


def form(s):
    c.append(n.v4.new_code_cell(s, metadata={"cellView": "form"}))


md(
    """# Week 11: frozen image and catalogue fusion

Sample B · presence v3.2 · validation only. Four matched arms: image alone or image + 14 catalogue inputs, each with a linear L2 head or a 16-unit ReLU head. The existing log-loss-selected catalogue LightGBM is a reference, not a newly fitted model.

**Setup:** Upload this notebook to Colab. The catalogue bundle is embedded in this notebook. The existing frozen embedding must be at `MyDrive/AstroWeek11/runs/20261206T100444685357Z/frozen_fusion.npz`. Run the cells in order. CPU works; a GPU is optional for the neural cells. No test set is accessed. Outputs go to a new timestamped Drive folder.

The same validation set has already selected the frozen image and catalogue references and also selects neural checkpoints. Results and paired intervals are exploratory, not an independent final test. The catalogue includes derived quantities that can incorporate mid-infrared fluxes, affecting comparisons with image-only inputs (see `Runs/2026-11-28_tabular_fair_comparison_v1/scripts/tfc_features.py` in the project)."""
)
payload = base64.b64encode((out / "week11_fusion_inputs.zip").read_bytes()).decode(
    "ascii"
)
chunks = "\n".join("    " + repr(chunk) for chunk in textwrap.wrap(payload, 100))
form(
    '#@title Restore the embedded catalogue bundle { display-mode: "form" }\nimport base64\nfrom pathlib import Path\nembedded_bundle = (\n'
    + chunks
    + "\n)\narchive = Path('/content/week11_fusion_inputs.zip')\narchive.write_bytes(base64.b64decode(embedded_bundle))\ndel embedded_bundle\nprint('Embedded catalogue bundle restored.')"
)
code(
    f"""from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, zipfile, random, copy, sys, platform
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.special import expit, logit
from sklearn.metrics import log_loss, average_precision_score, brier_score_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression
from google.colab import drive
drive.mount('/content/drive')
project = Path('/content/drive/MyDrive/AstroWeek11')
archive = Path('/content/week11_fusion_inputs.zip')
embedding_path = project / 'runs/20261206T100444685357Z/frozen_fusion.npz'
work = Path('/content/week11_fusion'); work.mkdir(exist_ok=True)
out = project / 'fusion_runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out.mkdir(parents=True)
def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
assert sha256(archive) == '{sha}', 'Wrong companion archive'
with zipfile.ZipFile(archive) as z: z.extractall(work)
print('Output folder:', out)
"""
)
md(
    """## 1. Join the frozen embeddings by clump ID

Check the full row set, labels, partition, branch and frozen-head predictions before fitting anything. The embedding file is large; hashing it also records the exact file used."""
)
code(
    """rows = pd.read_csv(work/'catalogue_rows.csv', float_precision='round_trip')
provenance = json.loads((work/'provenance.json').read_text()); features=provenance['features']
head = np.load(work/'head.npz'); receipt = json.loads((work/'receipt.json').read_text())
z = np.load(embedding_path, allow_pickle=False)
assert str(z['branch']) == 'frozen'
ids = pd.DataFrame({'clump_id':z['clump_id'], 'embed_partition':z['partition'], 'position':np.arange(len(z['clump_id']))})
assert ids.clump_id.is_unique and rows.clump_id.is_unique
joined = rows.merge(ids, on='clump_id', how='outer', validate='one_to_one', indicator=True)
assert (joined._merge == 'both').all() and (joined.partition == joined.embed_partition).all()
joined = joined.sort_values('position').reset_index(drop=True)
assert len(joined)==12111 and joined.partition.value_counts().to_dict()=={'train':10302,'validation':1809}
assert set(joined.y)=={0,1} and joined.reference_probability.notna().equals(joined.partition.eq('validation'))
assert joined.probability_class_1.notna().equals(joined.partition.eq('validation'))
E = z['embedding']; assert E.shape==(12111,7680) and np.isfinite(E).all()
tr=np.flatnonzero(joined.partition.eq('train')); va=np.flatnonzero(joined.partition.eq('validation'))
y=joined.y.to_numpy(dtype=int); yv=y[va]
frozen_logits=((E[va].astype('float64')-head['mean'])/head['scale']) @ head['coef'].reshape(-1) + float(head['bias'])
reference=joined.reference_probability.to_numpy()[va]
np.testing.assert_allclose(frozen_logits, logit(reference), atol=.001, rtol=0)
np.testing.assert_allclose(log_loss(yv,expit(frozen_logits)),receipt['saved_log_loss'],atol=.00001,rtol=0)
np.testing.assert_allclose(log_loss(yv,joined.probability_class_1.to_numpy()[va]),.4890,atol=.0001,rtol=0)
print('Frozen loss:', log_loss(yv,expit(frozen_logits)), 'max logit difference:', np.max(abs(frozen_logits-logit(reference))))
print('LightGBM reference loss:',log_loss(yv,joined.probability_class_1.to_numpy()[va]))
print(joined.groupby('partition').y.agg(['size','mean']))
"""
)
md(
    """## 2. Fit preprocessing on training clumps

Image columns use the frozen head's training means and scales. Catalogue columns use signed log1p on the first 12, training medians and training means/scales. Missing values are imputed using the training median, without extra indicator columns. Both head architectures receive exactly the same processed input for a given modality."""
)
code(
    """raw=joined[features].astype(float).replace([np.inf,-np.inf],np.nan)
flags=[]
logged=raw.copy()
for k in features[:12]: logged[k]=np.sign(raw[k])*np.log1p(np.abs(raw[k]))
median=logged.iloc[tr].median(); assert median.notna().all()
filled=logged.fillna(median); center=filled.iloc[tr].mean(); scale=filled.iloc[tr].std(ddof=0).replace(0,1)
cat=((filled-center)/scale).to_numpy(dtype='float32')
assert cat.shape[1]==14
image=((E-head['mean'])/head['scale']).astype('float32')
assert np.isfinite(cat).all() and np.isfinite(image).all()
X={'image':image, 'image_catalogue':np.column_stack([image,cat])}
preprocess={'features':features,'missing_indicators':flags,'median':median.to_dict(),'center':center.to_dict(),'scale':scale.to_dict(),'image_center_and_scale':'head.npz (source hash in provenance)'}
(out/'preprocessing.json').write_text(json.dumps(preprocess,indent=2))
print('Catalogue columns:', cat.shape[1])
"""
)
md(
    """## 3. Linear L2 heads

Both use the frozen image head's selected penalty λ=1, with scikit-learn `C=1/(n_train × λ)`; the intercept is unpenalized. This is a fixed, matched penalty, not a new validation grid search. The frozen image reference is retained separately."""
)
code(
    """pred=joined.iloc[va][['clump_id','y','cluster_id','tile']].reset_index(drop=True).copy()
pred['frozen_image']=reference; pred['catalogue_lgbm']=joined.probability_class_1.to_numpy()[va]
for modality, x in X.items():
    model=LogisticRegression(C=1/len(tr),solver='lbfgs',max_iter=1000,tol=1e-6)
    model.fit(x[tr], y[tr])
    if model.n_iter_[0] >= model.max_iter: raise RuntimeError('Linear head did not converge: '+modality)
    pred[modality+'_linear']=model.predict_proba(x[va])[:,1]
    np.savez(out/(modality+'_linear.npz'),coef=model.coef_,intercept=model.intercept_)
    print(modality, 'iterations', model.n_iter_[0], 'validation loss', log_loss(yv,pred[modality+'_linear']))
"""
)
md(
    """## 4. Train 16-unit ReLU heads

Each modality and seed has its own model, optimizer, best checkpoint and patience counter. Three seeds show initialization variability. The code below displays the training loop: predict, measure binary cross-entropy, backpropagate, update, and evaluate. Validation log loss selects each checkpoint. Fixed choices: Adam, learning rate 0.001, batch 256, weight decay 0.0001, max 50 epochs, patience 6. Weights are saved per seed; no test rows are used."""
)
code(
    """device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
seeds=[42,17,103]; histories=[]
def train_mlp(modality, x, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model=nn.Sequential(nn.Linear(x.shape[1],16),nn.ReLU(),nn.Linear(16,1)).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    xt=torch.from_numpy(x[tr])
    yt=torch.from_numpy(y[tr].astype('float32'))
    xv=torch.from_numpy(x[va]).to(device)
    yval=torch.from_numpy(yv.astype('float32')).to(device)
    best=float('inf'); best_epoch=0; best_state=None
    for epoch in range(1,51):
        model.train()
        order=np.random.default_rng(seed+epoch).permutation(len(tr))
        total=0.
        for start in range(0,len(order),256):
            idx=order[start:start+256]
            xb=xt[idx].to(device)
            yb=yt[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(xb).flatten()
            loss=nn.functional.binary_cross_entropy_with_logits(logits,yb)
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(idx)
        model.eval()
        with torch.no_grad(): val=float(nn.functional.binary_cross_entropy_with_logits(model(xv).flatten(),yval))
        if not np.isfinite(val): raise ValueError('Non-finite validation loss')
        histories.append(dict(modality=modality,seed=seed,epoch=epoch,train_loss=total/len(tr),val_loss=val))
        if val < best-1e-6:
            best=val; best_epoch=epoch; best_state=copy.deepcopy(model.state_dict())
        print(f'{modality} seed {seed} epoch {epoch}: train {total/len(tr):.5f} validation {val:.5f} best {best_epoch}',flush=True)
        if epoch-best_epoch>=6: break
    model.load_state_dict(best_state); torch.save(best_state,out/f'{modality}_mlp_seed{seed}.pt')
    with torch.no_grad(): p=torch.sigmoid(model(xv).flatten()).cpu().numpy()
    return p,best_epoch

best_epochs={}
for modality,x in X.items():
    for seed in seeds:
        p,ep=train_mlp(modality,x,seed)
        pred[f'{modality}_mlp_s{seed}']=p; best_epochs[f'{modality}_s{seed}']=ep
pd.DataFrame(histories).to_csv(out/'training_history.csv',index=False)
"""
)
md(
    """## 5. Paired validation results

Report each seed separately. Differences in row-wise log loss are resampled by spatial cluster, preserving the pairing. The interval describes validation-sample variability and does not correct for repeated model selection. Negative differences favor the first model."""
)
code(
    """names=[c for c in pred if c not in ['clump_id','y','cluster_id','tile']]
def rowloss(p):
    p=np.clip(np.asarray(p,dtype=float),1e-15,1-1e-15)
    return -np.where(yv==1,np.log(p),np.log1p(-p))
scores=[]
for name in names:
    p=pred[name].to_numpy(dtype='float64'); pred[name+'_row_log_loss']=rowloss(p)
    scores.append(dict(model=name,log_loss=log_loss(yv,p),average_precision=average_precision_score(yv,p),brier=brier_score_loss(yv,p),roc_auc=roc_auc_score(yv,p)))
scores=pd.DataFrame(scores); print(scores.to_string(index=False))
for modality in X:
    sub=scores[scores.model.isin([f'{modality}_mlp_s{s}' for s in seeds])]
    print(modality, 'mean per-seed log loss:', sub.log_loss.mean())
pairs=[('image_catalogue_linear','image_linear'),('image_linear','frozen_image'),('image_catalogue_linear','catalogue_lgbm')]
pairs += [(f'image_catalogue_mlp_s{s}',f'image_mlp_s{s}') for s in seeds]
pairs += [(f'image_catalogue_mlp_s{s}',ref) for s in seeds for ref in ('frozen_image','catalogue_lgbm')]
pairs += [(f'{m}_mlp_s{s}',f'{m}_linear') for m in X for s in seeds]
cluster=np.unique(pred.cluster_id,return_inverse=True)[1]; sizes=np.bincount(cluster); comparisons=[]
for a,b in pairs:
    d=pred[a+'_row_log_loss']-pred[b+'_row_log_loss']; sums=np.bincount(cluster,weights=d)
    rng=np.random.default_rng(42); draws=[]
    for _ in range(2000):
        ix=rng.integers(len(sizes),size=len(sizes)); draws.append(sums[ix].sum()/sizes[ix].sum())
    lo,hi=np.quantile(draws,[.025,.975]); comparisons.append(dict(model=a,reference=b,delta=d.mean(),lower=lo,upper=hi))
paired=pd.DataFrame(comparisons); print(paired.to_string(index=False))
pred.to_csv(out/'validation_predictions_and_row_losses.csv',index=False); scores.to_csv(out/'validation_scores.csv',index=False); pd.DataFrame([{'model':m+'_mlp_mean_per_seed', 'mean_log_loss':scores.loc[scores.model.isin([f'{m}_mlp_s{s}' for s in seeds]),'log_loss'].mean()} for m in X]).to_csv(out/'mlp_mean_seed_scores.csv',index=False); paired.to_csv(out/'paired_cluster_bootstrap.csv',index=False)
import sklearn, scipy
settings={'embedding_sha256':sha256(embedding_path),'bundle_sha256':sha256(archive),'label_version':'v3.2','branch':'frozen','n_train':len(tr),'n_validation':len(va),'lambda':1.,'linear_C':1/len(tr),'seeds':seeds,'best_epochs':best_epochs,'mlp':{'hidden':16,'optimizer':'Adam','lr':.001,'weight_decay':.0001,'batch_size':256,'patience':6,'max_epochs':50},'bootstrap':{'clusters':len(sizes),'draws':2000,'seed':42},'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'device':str(device),'provenance':provenance}
(out/'settings.json').write_text(json.dumps(settings,indent=2,default=str)); print('Saved to',out)
"""
)
import black

for cell in c:
    if cell.cell_type == "code" and cell.metadata.get("cellView") != "form":
        cell.source = black.format_str(cell.source, mode=black.Mode())
nb = n.v4.new_notebook(
    cells=c,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
)
n.write(nb, out / "Week11_fusion.ipynb")
