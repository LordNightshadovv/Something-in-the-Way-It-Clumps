from pathlib import Path
import hashlib, nbformat as nb

D = Path(__file__).resolve().parents[1]
sha = hashlib.sha256((D / "fusion_test_inputs.zip").read_bytes()).hexdigest()
N = nb.v4.new_notebook()
c = N.cells
md = lambda x: c.append(nb.v4.new_markdown_cell(x))
code = lambda x: c.append(nb.v4.new_code_cell(x))
md(
    """# Frozen fusion comparisons: validation and held-out test

This notebook applies already trained heads to the same sample-B clumps for presence, binary class and mean class. It performs **no training or model selection**. It first verifies the frozen archive, reconstructs validation image features for 12 clumps and replays **all** stored validation predictions before permitting held-out inference. After the held-out image features are extracted, and before any fusion or catalogue scoring, it also replays the frozen 1 December image-only heads on them and requires agreement with that run's stored predictions. Choose a GPU in Colab for image feature extraction.

The test partition was already scored in the 1 December round; these fusion heads were developed afterward. This is a post-test evaluation, not a fresh untouched final test.

Open this notebook in Colab and authorize access to Google Drive when prompted. The notebook looks in the top level of **My Drive** for `fusion_test_inputs.zip`. If that ZIP is absent, it assembles it from `fusion_test_inputs.zip.part01`, `fusion_test_inputs.zip.part02`, and `fusion_test_inputs.zip.part03` in the same folder. The default `RUN_TEST = True` reveals test results after validation passes; set it to `False` for validation alone. The final cell downloads a ZIP of predictions, metrics, 2,000-draw paired sky-block intervals and run settings. Colab storage is temporary.

The matched comparison is fusion minus image-only, separately for linear and each MLP seed (42, 17, 103), plus the mean of the three seed-specific metric differences. Negative log-loss or RMSE differences favor fusion. Coordinates define 0.5° longitude × latitude sky blocks; percentile intervals represent sample uncertainty and are not a correction for earlier selection on validation. The catalogue references are presence: round-3 LightGBM log-loss-optimal seed 42; binary: round-3 LightGBM frozen seed 42; mean class: round-2 LightGBM shared B. The 14 catalogue quantities can include derived mid-infrared information."""
)
code(
    "RUN_TEST = True  # Set False for validation only; test always follows validation gates.\n"
)
md("## 1. Load and verify the companion from Google Drive")
code(
    f"""from pathlib import Path
import hashlib, json, shutil, tempfile, zipfile
from google.colab import drive, files

expected_archive = '{sha}'
archive = Path('/content/fusion_test_inputs.zip')

def companion_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

if not archive.is_file() or companion_sha256(archive) != expected_archive:
    drive.mount('/content/drive')
    drive_archive = Path('/content/drive/MyDrive') / archive.name
    if drive_archive.is_file():
        sources = [drive_archive]
    else:
        sources = [drive_archive.with_name(f'{{archive.name}}.part{{number:02d}}') for number in range(1, 4)]
        missing = [source.name for source in sources if not source.is_file()]
        if missing:
            raise FileNotFoundError(
                f'Place {{archive.name}} or all three companion parts in {{drive_archive.parent}}. '
                f'Missing parts: {{", ".join(missing)}}.'
            )
    with tempfile.TemporaryDirectory(dir=archive.parent) as staging_dir:
        staged = Path(staging_dir) / archive.name
        with staged.open('wb') as output:
            for source in sources:
                with source.open('rb') as stream:
                    shutil.copyfileobj(stream, output, length=4 << 20)
        if companion_sha256(staged) != expected_archive:
            source_names = ', '.join(source.name for source in sources)
            raise ValueError(f'Companion SHA-256 mismatch for {{source_names}} in {{drive_archive.parent}}')
        staged.replace(archive)

w=Path('/content/fusion_input');w.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    assert all(not Path(i.filename).is_absolute() and '..' not in Path(i.filename).parts for i in z.infolist())
    z.extractall(w)
manifest=json.loads((w/'manifest.json').read_text())
for n,h in manifest.items():
    obj=hashlib.sha256()
    with open(w/n,'rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''): obj.update(chunk)
    assert obj.hexdigest()==h,n
print('Companion and all members verified.')"""
)
md("## 2. Load the frozen inference code")
source = (D / "scripts/inference.py").read_text()
markers = ["def predict(", "def val(", "def losses(", "def report("]
for marker in markers:
    before, source = source.split(marker, 1)
    code(before)
    source = marker + source
code(source)
md("## 3. Check feature extraction and reproduce saved validation predictions")
code(
    """validation_gate_passed=False
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');PT.set_strict_fp32()
print('Extraction device:',device,'(CPU is much slower)')
weights=Path('/content/convnext_tiny.pth');weights_sha='983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'
if not weights.exists() or sha(weights)!=weights_sha:
    torch.hub.download_url_to_file(ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url,str(weights),hash_prefix=weights_sha)
require(sha(weights)==weights_sha,'Unexpected backbone weights')
backbone=PT.build_backbone('convnext_tiny',torch.load(weights,map_location='cpu',weights_only=True)).to(device)
z=np.load(W/'validation_embedding.npz'); ids=pd.read_csv(W/'parity_ids.csv');lookup=pd.DataFrame({'clump_id':z['clump_id'],'ix':np.arange(len(z['clump_id']))});ids=ids.merge(lookup,on='clump_id',validate='one_to_one')
reconstructed=extract(np.load(W/'parity_images.npy'),np.load(W/'parity_pool.npy'),backbone,device)
np.testing.assert_allclose(reconstructed,z['embedding'][ids.ix],atol=1e-4,rtol=1e-4)
print('All 7,680 features per validation parity clump agree; maximum absolute error:',np.max(np.abs(reconstructed-z['embedding'][ids.ix])))
VAL_DIR=ROOT/'validation';VAL_DIR.mkdir(exist_ok=True)
for task in TASKS:
    r,E,ref=val(task);p=predict(task,r,E);ref=ref.set_index('clump_id').loc[r.clump_id]
    for name,v in p.items():
        # Mean-class saved raw columns retain unclipped values when present.
        col=name+'_raw' if task=='mean_class' and name+'_raw' in ref else name
        np.testing.assert_allclose(v,ref[col].to_numpy(),atol=2e-5,rtol=2e-5,err_msg=task+' '+name)
    print(task, 'all saved fusion and image-only row predictions reproduced:',len(r))
    report(task,r,p,'validation',VAL_DIR)
validation_gate_passed=True
print('Validation gates passed.')"""
)
md("## 4. Apply to the held-out sample, if selected")
code(
    """if RUN_TEST:
    require(validation_gate_passed, 'Run the current validation gate first')
    ix=pd.read_csv(W/'B_index.csv');images=np.load(W/'B_X_allsub.npy',mmap_mode='r');ell=np.load(W/'B_ellipse.npy',mmap_mode='r')
    require(len(ix)==len(images)==len(ell),'Array rows are not aligned')
    # Extract in archive order so rows are reproducible; use original area-weighted 7×7 pooling.
    pools=PL.ellipse_cell_weights(ell);emb=extract(images,pools,backbone,device)
    # Gate the test image path (pooling, row order, extraction) against the 1 Dec frozen image heads before any fusion or catalogue scoring.
    replay=image_replay_gate(emb,ix.clump_id.to_numpy())
    TEST_DIR=ROOT/'test';TEST_DIR.mkdir(exist_ok=True)
    for task in TASKS:
        r=heldout(task);E=emb[r.export_position.to_numpy(dtype=int)];p=predict(task,r,E);report(task,r,p,'test',TEST_DIR)
else:
    print('Validation only. Set RUN_TEST = True and rerun from the top to reveal held-out results.')
import scipy,sklearn
(ROOT/'settings.json').write_text(json.dumps({'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'catalogue_references':{'presence':'round-3 lgbm_logloss_optimal seed 42','binary_class':'round-3 lgbm_frozen seed 42','mean_class':'round-2 shared B lightgbm'},'mode':'test' if RUN_TEST else 'validation','image_replay_max_abs_diff':replay if RUN_TEST else None,'image_replay_atol':IMAGE_REPLAY_ATOL,'seeds':list(SEEDS),'bootstrap_draws':2000,'bootstrap_seed':42,'block_degrees':0.5,'archive_sha256':expected_archive,'backbone_sha256':weights_sha,'torch':torch.__version__,'torchvision':torchvision.__version__,'difference':'first minus second; negative favors first','mlp_summary':'mean of the three per-seed metrics, not ensemble prediction'},indent=2))"""
)
md("## 5. Download results")
code(
    """import shutil
zip_path=shutil.make_archive(str(ROOT),'zip',root_dir=ROOT.parent,base_dir=ROOT.name)
print('Results:',zip_path,'SHA-256:',sha(zip_path));files.download(zip_path)"""
)
N.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "colab": {"name": "Frozen fusion comparison"},
}
nb.write(N, D / "Fusion_heldout_inference.ipynb")
print("Notebook written")
