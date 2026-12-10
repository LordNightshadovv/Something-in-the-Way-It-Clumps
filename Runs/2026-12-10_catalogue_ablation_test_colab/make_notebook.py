from pathlib import Path
import hashlib, json, zipfile

H = Path(__file__).resolve().parent
z = H / "catalogue_ablation_test_inputs.zip"
pin = hashlib.sha256(z.read_bytes()).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}


def code(s):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": s.splitlines(True),
    }


cells = [
    md(
        """# Catalogue ablation: test set\n\nPost-test explanatory analysis for sample B, cell D, buffer 0. This reuses the Dec 9 feature sets and train rows. It is not independent confirmation. Run on a CPU runtime; the runtime installs LightGBM 4.6.0. Outputs are written to a new timestamped directory.\n"""
    ),
    code(
        """import sys, subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "numpy==2.4.6", "pandas==2.2.3", "scipy==1.16.3", "scikit-learn==1.6.1", "lightgbm==4.6.0", "joblib==1.6.0", "threadpoolctl==3.8.0"])\n"""
    ),
    md(
        """## Upload the input package\nChoose `catalogue_ablation_test_inputs.zip`. The SHA-256 check pins the exact frozen package and verifies each member against its receipt.\n"""
    ),
    code(
        f"""from google.colab import files\nimport hashlib, zipfile, json, pathlib, shutil, sys, os, datetime, tempfile, subprocess\nEXPECTED = "{pin}"\nuploaded = files.upload()\nassert len(uploaded)==1\nzipbytes = next(iter(uploaded.values()))\nassert hashlib.sha256(zipbytes).hexdigest()==EXPECTED, "Unexpected input zip"\nwork=pathlib.Path(tempfile.mkdtemp(prefix='catalogue_ablation_test_',dir='/content'))\nzipfile.ZipFile(__import__('io').BytesIO(zipbytes)).extractall(work)\nreceipt=json.loads((work/'receipt.json').read_text())\nfor name, expected in receipt['files_sha256'].items():\n    assert hashlib.sha256((work/name).read_bytes()).hexdigest()==expected, name\nprint('Input verified:',EXPECTED)\n"""
    ),
    md(
        """## Run all fits and paired intervals\nThe output contains predictions, metrics, selected-C metadata and paired contrasts for every non-full set. Three-seed summaries average the metrics, rather than the predictions. Binary class is descriptive. Every run writes to its own timestamped results directory, so if this cell stops early it can be run again without uploading the package again.\n"""
    ),
    code(
        """import pandas as pd, datetime
from IPython.display import display
print('Train / validation / test cohort sizes:')
display(pd.DataFrame([{'task': task, **{part: len(pd.read_csv(work/f'data/{task}_{part}.csv')) for part in ('train','validation','test')}} for task in ('presence','binary_class','mean_class')]))
out=work/('results_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
print('Results directory:', out)
runner = "import sys; sys.path.insert(0,sys.argv[1]+'/code'); from run import run; run(sys.argv[1],sys.argv[2],jobs=2)"
os.environ['INPUT_ZIP_SHA256']=EXPECTED
result=subprocess.run([sys.executable,'-c',runner,str(work),str(out)])
if result.returncode:
    gate=out/'validation_reproduction_gate.csv'
    if gate.exists():
        print("Worker stopped. Downloading the validation-gate table for diagnosis; results may be incomplete.")
        files.download(str(gate))
    raise RuntimeError("Analysis stopped; see worker output and gate diagnostic.")
"""
    ),
    md(
        "## Results\nIntervals are paired set-minus-full 95% sky-block intervals; positive loss or RMSE means performance worsens when the feature group is removed. Binary class is descriptive."
    ),
    code(
        """import pandas as pd
from IPython.display import display
print('Full-set test metrics:'); m=pd.read_csv(out/'aggregated_metrics.csv'); display(m[m.feature_set=='full'])
print('Group verdicts (post-test, exploratory):'); display(pd.read_csv(out/'group_verdicts.csv'))
d=pd.read_csv(out/'paired_differences.csv'); q=d[(d.scheme=='block') & (d.aggregation=='mean3') & d.feature_set.str.startswith('drop_group_') & (((d.task!='mean_class') & (d.metric=='log_loss')) | ((d.task=='mean_class') & (d.metric=='rmse')))].copy()
q['feature_group']=q.feature_set.str.replace('drop_group_','',regex=False)
display(q[['task','model','feature_group','metric','delta','lo','hi','n_groups','n_finite']].rename(columns={'delta':'set minus full','lo':'95% lower','hi':'95% upper','n_groups':'sky blocks'}))
"""
    ),
    md(
        "## Download outputs\nRe-run this cell to download again without repeating the fits."
    ),
    code(
        """assert (out/"COMPLETE.json").is_file(), "Run did not complete; partial outputs cannot be downloaded as a completed result."
archive=shutil.make_archive(str(work/'catalogue_ablation_test_outputs'),'zip',root_dir=out)
files.download(archive)
"""
    ),
]
for i, cell in enumerate(cells):
    cell["id"] = f"stage-{i:02d}"

(H / "Catalogue_Ablation_Test.ipynb").write_text(
    json.dumps(
        {
            "cells": cells,
            "metadata": {
                "colab": {"name": "Catalogue_Ablation_Test.ipynb"},
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        },
        indent=1,
    )
)
