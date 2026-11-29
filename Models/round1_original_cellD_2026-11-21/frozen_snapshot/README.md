# Week 9 pre-test model freeze

Cell D, zero buffer, 14 mapped features, equal clump weights. Each cell D sweep contains its full grid, per-seed validation scores, predictions, and the fitted seed-42 model and transforms for each selected configuration. Classification and presence maximize three-seed mean macro F1. Mean-class regression minimizes three-seed mean bounded MSE. Use the saved classifier decision rule. The four cell A pilot models are historical backups. Only the six cell D models are designated for test evaluation.

From this project layout, run the frozen scripts/score_frozen.py with the snapshot directory and a new output directory as its two arguments. It verifies hashes and replays validation before evaluating the test partition. Use a compatible environment and trusted local joblib files. The frozen spatial and assembly inputs are referenced by path and hash in the sweep receipts.
