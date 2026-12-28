## 1. Goal & Standardized Pipeline
- Binary mCNV activity classification using `swin_tiny` (`swin_tiny_patch4_window7_224`) + `LLRD_FULL` (`backbone_lr_mult=0.1`, `llrd_decay=0.85`) + per-fold temperature scaling (`TS`).
- Standardized across all 3 modalities (`OCT0`, `OCT1`, `OCTA3`) on:
  - **Loss & sampling**: `FocalBCELoss` (`gamma=2.0`, `alpha_pos=0.5` -> `[0.5, 0.5]`), **No Weighted Sampler (`NoWS`)** to prevent minority-class memorization and prior shift before meta-learner stacking.
  - **Regularization & augmentations**: `drop_rate=0.2`, `drop_path_rate=0.0`, `weight_decay=0.05`, `label_smoothing=0.0`, `RandomResizedCrop(224, scale=(0.85, 1.0))`, `RandomHorizontalFlip(0.5)`, `RandomRotation(5)`, `GaussianBlur` ON (`no_blur=False`).
  - **Manifest**: `outputs/manifests/master_split/master_manifest_paired_5fold.csv` (`873` train_valid / `77` pts; `119` test / `11` pts; 5 patient-disjoint folds).
- Codebase includes modular CLI flags: `--warmup_epochs`, `--grad_accum`, `--label_smoothing`, `--drop_rate`, `--drop_path_rate`, `--backbone_lr_mult`, `--llrd_decay`, `--no_blur`, `--crop_scale_min`, `--weight_decay`, `--swin_no_wd_pos`, `--seed`.

## 2. Locked Final Modality Configs (Unified Loss & Augmentations; 5-Fold OOF Calibrated, `seed=42`)
Only `--learning_rate` (and `--warmup_epochs 5` on `OCTA3`) differs across the 3 locked models:
- **`OCT0`** (Option B — unified aug): `lr=0.0012`, `gamma=2.0`, `alpha_pos=0.5`, `WU=0`, `NoWS`, `Blur ON`, `crop_scale_min=0.85`
  - `bce_cal=0.2108`, `brier_cal=0.0602`, `pr_cal=0.7452`, `auc_cal=0.9337`, `fold_std=0.0460`, `ep_mean=27.4` (`14–35`), `T*=0.72–1.18` `[OK]`
  - Existing `seed=42` run tag: `NoWS_S1_OCT0_Abl_Focal2_A0.5_LR1.2e-3_1221_201131_LLRD_FULL_BS16_LR0.0012_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100`
- **`OCT1`**: `lr=0.0008`, `gamma=2.0`, `alpha_pos=0.5`, `WU=0`, `NoWS`, `Blur ON`, `crop_scale_min=0.85`
  - `bce_cal=0.2452`, `brier_cal=0.0697`, `pr_cal=0.6560`, `auc_cal=0.8915`, `fold_std=0.0400`, `ep_mean=14.4` (`9–18`), `T*=0.69–1.65` `[OK]`
  - Existing `seed=42` run tag: `NoWS_S1_OCT1_Abl_Focal2_A0.5_LR8e-4_1221_211933_LLRD_FULL_BS16_LR0.0008_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100`
- **`OCTA3`**: `lr=0.0005`, `gamma=2.0`, `alpha_pos=0.5`, `WU=5`, `NoWS`, `Blur ON`, `crop_scale_min=0.85`
  - `bce_cal=0.3287`, `brier_cal=0.1000`, `pr_cal=0.3471`, `auc_cal=0.7904`, `fold_std=0.0333`, `ep_mean=8.4` (`4–14`), `T*=0.36–1.32`
  - Existing `seed=42` run tag: `OCTA3_Probe_Focal2_A0.5_LR5e-4_Warmup5_1222_202754_LLRD_FULL_BS16_LR0.0005_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_WU5_EP100`

## 3. Stage 2 & `OCTA3` Probe Summary (Completed & Audited)
- **Stage 2 (`run_nows_stage2_enhance.sh` + `rerun_octa3_s2_ga2.sh`)**: All **12/12** runs complete and audited (`0` errors); leaderboard saved to `outputs/stage2_selection_leaderboard.csv`.
  - `OCT0` best non-uniform alt: `NoWS_S2_OCT0_Abl_NoBlur_Crp092` (`no_blur=True, crop_scale_min=0.92`) achieved `bce_cal=0.1924`, `pr_cal=0.7657`, `auc_cal=0.9426`, `ep_mean=18.4` (passed over in favor of Option B for cross-modality augmentation uniformity).
  - `OCT1`: None of the 5 Stage 2 ablations beat S1 `LR8e-4`.
  - `OCTA3` `PureBCE` reference (`Phase2_OCTA3_Abl_PureBCE_NoWS_1218_011548`, `lr=0.0003`, `gamma=0`): `bce_cal=0.3174`, `brier_cal=0.0933`, `pr_cal=0.4244`, `auc_cal=0.7900`, `ep_mean=5.4` `[EP_LOW]` (stronger BCE/PR-AUC, passed over in favor of unified `Focal γ=2` + `WU5`).
- **`OCTA3` `Focal2` LR Probes (`gamma=2, alpha=0.5, NoWS`)**:
  - `LR5e-4 + WU5` (**locked**): `auc_cal=0.7904`, `bce_cal=0.3287`, `pr_cal=0.3471`, `fold_std=0.0333`, `ep_mean=8.4`
  - `LR8e-4`: `auc_cal=0.7894`, `bce_cal=0.3379`, `pr_cal=0.4149`, `fold_std=0.0676`, `ep_mean=19.6`
  - `LR8e-4 + WU5`: `auc_cal=0.7668`, `bce_cal=0.3355`, `pr_cal=0.3963`, `fold_std=0.0571`, `ep_mean=13.0`
  - `LR5e-4`: `auc_cal=0.7826`, `bce_cal=0.3432`, `pr_cal=0.3737`, `fold_std=0.0605`, `ep_mean=12.2`
- **`OCTA3` Anti-Overfit Probes (`PureBCE`, earlier)**: `DP02_DR03_WU5` (`auc=0.7800`), `LS01_GA2_WU5` (`0.7747`), `Combo_AntiFit` (`0.7728`), `NoBlur_NoPosWD` (`0.7464`), `LRMul003_WU5` (`0.7427`).

## 4. Stage 3 — 3-Seed Stability Check (`seeds = 42, 100, 2026`, Completed & Audited)
All 6 new runs (`run_stage3_3seed.sh`, `stage3_3seed.log`) + 3 existing `seed=42` runs audited (`9/9` PASS, `0` errors):
- **`OCT0`** (`lr=0.0012`, `WU=0`):
  - Single-seed (`mean ± SD`): `bce_cal=0.2072 ± 0.0051`, `brier_cal=0.0594 ± 0.0015`, `pr_cal=0.7533 ± 0.0082`, `auc_cal=0.9314 ± 0.0038`
  - **3-seed logit-avg OOF**: `bce=0.1778`, `brier=0.0503`, `pr=0.8051`, `auc=0.9498`
  - Run tags: `NoWS_S1_OCT0_Abl_Focal2_A0.5_LR1.2e-3_1221_201131_*` (`42`), `NoWS_S3_OCT0_Final_LR1.2e-3_Seed100_1222_223434_*` (`100`), `NoWS_S3_OCT0_Final_LR1.2e-3_Seed2026_1222_225824_*` (`2026`)
- **`OCT1`** (`lr=0.0008`, `WU=0`):
  - Single-seed (`mean ± SD`): `bce_cal=0.2526 ± 0.0091`, `brier_cal=0.0729 ± 0.0028`, `pr_cal=0.6606 ± 0.0116`, `auc_cal=0.8828 ± 0.0140`
  - **3-seed logit-avg OOF**: `bce=0.2378`, `brier=0.0682`, `pr=0.6794`, `auc=0.8947` (`prob-avg`: `auc=0.8960`, `pr=0.6825`)
  - Run tags: `NoWS_S1_OCT1_Abl_Focal2_A0.5_LR8e-4_1221_211933_*` (`42`), `NoWS_S3_OCT1_Final_LR8e-4_Seed100_1222_231511_*` (`100`), `NoWS_S3_OCT1_Final_LR8e-4_Seed2026_1222_233603_*` (`2026`)
- **`OCTA3`** (`lr=0.0005`, `WU=5`):
  - Single-seed (`mean ± SD`): `bce_cal=0.3328 ± 0.0048`, `brier_cal=0.1008 ± 0.0013`, `pr_cal=0.3616 ± 0.0231`, `auc_cal=0.7851 ± 0.0076`
  - **3-seed logit-avg OOF**: `bce=0.3104`, `brier=0.0934`, `pr=0.4132`, `auc=0.8186`
  - Run tags: `OCTA3_Probe_Focal2_A0.5_LR5e-4_Warmup5_1222_202754_*` (`42`), `NoWS_S3_OCTA3_Final_LR5e-4_WU5_Seed100_1222_235502_*` (`100`), `NoWS_S3_OCTA3_Final_LR5e-4_WU5_Seed2026_1223_000807_*` (`2026`)

## 5. Meta-Learner Stacking & Held-Out Test Results (Completed)
- **Cohort cluster stats**: Train/Val = `873` exams / `77` pts (`113` active = `12.9%`, mean `11.34 ± 10.55`, median `9.0`, IQR `4–15`, range `1–63`); Held-Out Test = `119` exams / `11` pts (`21` active = `17.6%`, `0` patient overlap).
- **Primary locked pipeline (`ens_3seed` + `MetaLR_3Mod_Calib`, `C=0.3`, unweighted calibrated L2 LR)**:
  - Standardized weights: `OCT0=+1.447`, `OCT1=+0.634`, `OCTA3=+0.328`, `intercept=-3.085`.
  - **77-patient nested OOF (`B=5000` cluster CI)**: `AUROC=0.9583 [0.9267, 0.9805]`, `AUPRC=0.8281 [0.7340, 0.8991]`, `BCE=0.1652`, `Brier=0.0481`, `ECE=0.0209`. Ranked **#1 overall** across 13-model OOF meta-learner ablation (`outputs/meta_stacking_stage3/ens_3seed/meta_learner_oof_ablation.csv`).
  - **11-patient held-out test (`15` ckpts/modality, `B=5000` cluster CI)** (`outputs/final_test_evaluation_stage3/ens_3seed/`):
    - `MetaLR_3Mod_Calib`: `AUROC=0.8897 [0.7771, 0.9740]`, `AUPRC=0.7501 [0.4975, 0.9428]`, `BCE=0.2934`, `Brier=0.0838`, `ECE=0.0545` (vs `OCT0 0.8698`, `OCT1 0.8285`, `OCTA3 0.7590`, `p=0.044*` vs `OCTA3`).
    - **OOF-locked Youden (`thr=0.0786`)**: `Sens=76.2% (16/21)`, `Spec=82.7% (81/98)`, `NPV=94.2%`, `F1=0.593`, `BalAcc=79.4%`.
    - **OOF-locked Patient-Bootstrap 95%-LB Sens≥92% (`thr=0.0442`)**: `Sens=85.7% (18/21)`, `Spec=71.4% (70/98)`, `NPV=95.9%`, `BalAcc=78.6%` (`28` FP vs `41` `OCT0`, `80` `OCT1`, `73` `OCTA3`, `32` `OCT0+OCT1`).
- **Remaining / Next Steps (for revised journal submission)**:
  1. Generate **15-checkpoint ensemble Score-CAM** visualizations on held-out test cases (TP/FP/FN/TN & modality-complementarity panels).
  2. Compile final revised manuscript tables/figures (77-pt OOF + 11-pt test + meta-learner ablation + calibration/DCA).

## 6. Team Workspace & Shared Infrastructure (Migrated 2026-12-28)
- **Active Members**: `cbchueh` (CBChueh), `ricky` (Ricky), and `Webbie` (Webbie) under Linux group `ABOIL` (GitHub remote: `git@github.com:NTU-ABOIL/mCNV_classification.git`; `CB_testing` merged into `CBChueh` via PR #1 and deleted).
- **Directory Layout (`/srv/mCNV_ML/`)**:
  - **Dataset (read-only)**: `/srv/mCNV_ML/data/Correct_Preprocessed_delete` (compat symlink at `/srv/mCNV_ML/Correct_Preprocessed_delete`).
  - **Shared heavy artifacts** (group `ABOIL`, `g+s` + default ACL):
    - Checkpoints (`874G`): `/srv/mCNV_ML/shared/checkpoints`
    - Outputs (`725M`): `/srv/mCNV_ML/shared/outputs`
    - Python venv (`5.9G`): `/srv/mCNV_ML/shared/envs/.venv_Swin` (`/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python`)
  - **Isolated member Git workspaces** (each symlinks `checkpoints`, `outputs`, `.venv_Swin` -> `/srv/mCNV_ML/shared/...`, all ignored by `.gitignore`):
    - CBChueh: `/srv/mCNV_ML/workspaces/cbchueh/Swin_Meta` (branch `CBChueh`)
    - Ricky: `/srv/mCNV_ML/workspaces/ricky/Swin_Meta`
    - Webbie: `/srv/mCNV_ML/workspaces/webbie/Swin_Meta`
- **Portable Paths**: All 19 active Stage 3 / baseline / manuscript Python & Bash scripts resolve `PROJECT_ROOT` dynamically from `__file__` / `BASH_SOURCE[0]` (overridable via `MCNV_PROJECT_ROOT` / `MCNV_PYTHON`). Note: `training/eval.ipynb` (8 cells) and 38 legacy `/data/Irene/...` scripts still retain legacy paths if ever rerun.
- **DGX Spark Rules** (in `AGENTS.md`): Always check `nvitop` / `tmux ls` before launching GPU runs; prefix new run names and `tmux` sessions with `cb_` / `rk_` / `wb_`; jobs `> 5 min` run in detached `tmux` (Top `100%×75%` `nvitop`, Bottom-left `65%×25%` script+`tee`, Bottom-right `35%×25%` `watch` `free -h`+`nvidia-smi`); jobs `< 5 min` run directly.
- Do **not** copy or index large folders: `checkpoints/` (`874G`), `outputs/`, or legacy `Multimodal_outputs/` (`19G`).
