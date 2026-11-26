# Week 9 Maruccia tabular benchmark

Reconstruct the binary clump-class experiment in Maruccia et al. (2025) on the project's frozen spatial split. LightGBM is the replication estimator. A seeded scikit-learn Random Forest provides a second classifier on the same sample. [Week 9 task](https://app.clickup.com/t/123jdbamvkv) · [Paper, Sections 3–5 and Tables 1–4](https://doi.org/10.1016/j.ascom.2025.100985)

## Entry points

Run from this directory in a Python 3.9–3.11 virtual environment with the pinned packages. The loader expects the repository layout, including the v2 assembly CSVs and summary, v1 assembly summary, and the spatial partition CSVs. On a separate machine preserve the relative paths or pass the project directory with `scripts/run.py --root /path/to/project` before the subcommand.

```sh
python -m pip install -r requirements.txt
python scripts/run.py inspect --cell A --buffer 0
python scripts/run.py fit --cell A --buffer 0 --estimator lightgbm --output results/example-lgbm
python scripts/run.py fit --cell A --buffer 0 --estimator random_forest --output results/example-rf
```

A and 0 are example arguments. Choose the cell and buffer before reporting results. With both examples the pooled row IDs, feature definitions and split match. Compare validation macro F1, class-wise recall, confusion matrices and class support in the two run.json files. Native gain and impurity importance have different units. Compare ranks within each model. Each fit also saves per-clump validation predictions, the serialized model with training transforms, package versions, and input and code hashes. Each output path must be new.

For the six mapped Table 1 selected predictors, pass `--feature-set selected`. To rerun feature selection using ordinary training-only Boruta on the 14 mapped inputs, pass `--selection boruta` with the base feature set. Boruta reports tentative features separately and stops if none are confirmed. The paper used Boruta with SHAP for its preferred subset. Here the fixed overlap and ordinary Boruta are separate experiments. No hyperparameter search is performed.

After choosing the configuration using training and validation, score the saved model with `python scripts/run.py test --run results/example-lgbm --output results/final-test`. This command loads a trusted local model and writes predictions, the report and published reference numbers. Use the test partition for final evaluation only.

## Inputs and interpretation

- The label is defined for clumps with accepted Class I/II support. A mean class of exactly 1.5 belongs to class 0. Values above 1.5 belong to class 1. The loader applies the binary eligibility mask, paper sky bounds and complete-case filtering for the seven mapped physical features. Missing band measurements stay in the sample. LightGBM handles these natively. The forest uses training medians.
- Fourteen of sixteen base inputs are mapped. Five Herschel flux densities are scaled to 1 kpc using the catalogue distance, two colors are computed as negative 2.5 times the log flux ratio, and seven physical quantities come from the cleaned catalogue. A constant photometric zero-point offset cancels under training z-scoring. Six of eight published selected features map to these inputs. The W4–70 color and YSO density are omitted. The 135-feature enriched experiment and its 43-feature subset require different inputs. Their published scores describe a different information set.
- Upstream source matching, class assignment, coverage and spatial exclusions determine our cohort. The paper reports 6,079 starting objects and drops four with missing physical properties, leaving 3,552 class-0 and 2,523 class-1 clumps. The code records each local filter count and retains the frozen split. Direct object-level correspondence to those 6,075 objects is unverified.
- The LightGBM learning rate is 0.2 for 800 rounds, with 25 leaves for the full mapped set or 40 for selected inputs (Table 3). The RF comparator uses 100 trees. Both use seed 42 by default. The unweighted default decision rule is fixed for validation and test. Table 4 base-set accuracy is 0.63 with all or selected features. Its class-1 recall is 0.24 and 0.20 respectively. Compare the same partition role and metric, and account for changes in class balance.

## RTX 3090

CPU is the default. For LightGBM on a CUDA-enabled Linux installation, pass `--device cuda`. The RF estimator and Boruta forest use the CPU. To verify the server before fitting, run `nvidia-smi`, then run this synthetic backend check in the environment intended for training. It exercises the installed LightGBM binary and CUDA driver together.

```sh
python -c "import numpy as np, lightgbm as l; x=np.arange(256).reshape(128,2); l.LGBMClassifier(device_type='cuda',n_estimators=2).fit(x,x[:,0]>127); print(l.__version__)"
```

If the binary lacks CUDA support, use the installation procedure for the server's platform. PyTorch is unnecessary for this experiment. [LightGBM installation guide](https://lightgbm.readthedocs.io/en/v4.6.0/Installation-Guide.html)

## Continuous mean YSO class

Use `--task regression` with either estimator. The target is the cell’s saved mean class, (N_I + 2 N_II)/(N_I + N_II), for clumps with a defined mean. Each eligible clump contributes one squared-error term, including clumps with a single accepted candidate. The two fits below use the same rows, filters and 14 mapped base predictors. Cell A and buffer 0 are examples.

```sh
python scripts/run.py inspect --task regression --cell A --buffer 0
python scripts/run.py fit --task regression --estimator lightgbm --cell A --buffer 0 --output results/example-lgbm-reg
python scripts/run.py fit --task regression --estimator random_forest --cell A --buffer 0 --output results/example-rf-reg
```

LightGBM uses the L2 regression objective. Random Forest chooses splits by squared error and averages tree predictions. Regression initially uses the benchmark’s tree settings for LightGBM and 100 trees for Random Forest. The six-feature subset or train-only Boruta can be requested as in classification. Regression Boruta uses a regression forest.

Boosting can extrapolate beyond the label range. The saved regressor clips predictions to [1, 2] at inference. The CSV retains both raw and bounded predictions. The report gives equally weighted MSE, RMSE and MAE for the bounded prediction, plus raw MSE and the number clipped. Use the same `test --run ... --output ...` command after selecting a model. It reads the task from the saved run. Existing classification commands and saved classification runs use the binary task by default.
