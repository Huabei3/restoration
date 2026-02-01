OPIR Reproduction (arXiv:2601.10192v1)

This project implements the OPIR architecture from "From Physical Degradation Models to Task-Aware All-in-One Image Restoration" and aligns training details, data splits, and preprocessing with the paper. If a dataset referenced in the paper is missing under `public_datasets`, the loader will skip it while keeping the interface intact so you can add it later.

Key Architecture Components
- Two-stage inverse operator prediction. Stage 1 predicts an inverse operator and an uncertainty map; stage 2 refines restoration using the intermediate output and uncertainty map.
- KPN (kernel prediction network): U-Net backbone predicts a base per-pixel 3x3 inverse kernel and per-scale fusion weights.
- TAM (task-aware module): task embedding modulates the predicted kernels after operator prediction.
- Multi-scale filtering: shared 3x3 kernels applied with dilation (scales 1/2/3 by default) and fused with learned weights.
- Uncertainty map: per-pixel mean absolute kernel magnitude.

Loss (Appendix A)
- L = Lc + 0.05 * Le + 0.1 * Lf
- Charbonnier loss (eps=1e-3), Laplacian edge loss, and FFT frequency loss.

Training Details (Appendix B)
- Optimizer: Adam (beta1=0.9, beta2=0.999).
- LR: 2e-4 to 1e-7 with cosine annealing.
- Iterations: 4e5, batch size 32.
- Preprocessing: random 256x256 crop, horizontal and vertical flip.

Dataset Root
Default: `\\10.10.10.8\determined\alluxio\public\Image_Restoration\public_datasets` (edit in configs if needed).
List files using `/alluxio/public/...` or `/determined/alluxio/public/...` are mapped to the UNC path automatically.

Data Splits and Pairing (Aligned with Paper)
Derain
- Train: Rain1400, Rain13K, Outdoor-Rain, LHP-Rain, GT-RAIN (max 13,712 pairs).
- Eval: Rain100H, Rain100L, Test100, Test1200 (skipped if absent).
- Pairing uses `derain/rainy_train.txt` and `derain/gt_train.txt` with dataset-name filtering.

Desnow
- Snow100K: train/test splits from official folders.
- SRRS + CSD: random sampling 2,500 train and 2,000 eval pairs (seeded).

Dehaze
- RESIDE ITS and OTS_BETA for training (separate runs in task-aligned setting).
- SOTS-Indoor/SOTS-Outdoor for evaluation.

Project Layout
- `opir/models/`: OPIR, KPN U-Net, TAM
- `opir/data/`: dataset pairing, loaders, transforms
- `opir/losses/`: Charbonnier, edge, FFT, combined loss
- `scripts/`: train/eval entrypoints
- `configs/`: all-in-one and task-aligned configs

Run Training
All-in-one:
python scripts/train.py --config configs/opir_all_in_one.yaml

Task-aligned:
python scripts/train.py --config configs/opir_task_aligned_derain.yaml
python scripts/train.py --config configs/opir_task_aligned_desnow.yaml
python scripts/train.py --config configs/opir_task_aligned_dehaze_its.yaml
python scripts/train.py --config configs/opir_task_aligned_dehaze_ots.yaml

Evaluation
python scripts/eval.py --config configs/opir_all_in_one.yaml --checkpoint outputs/opir_all_in_one/latest.pt

Notes
- If a dataset path is missing, the loader will skip it and keep the interface for future data additions.
- The multi-scale dilation list is configurable in each config via `model.scales`.
