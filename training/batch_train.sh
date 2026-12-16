set -x

python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT0 \
    --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
    --note Phase1_log_grid_search --learning_rate 1e-4
python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCTA3 \
    --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
    --note Phase1_log_grid_search --learning_rate 1e-4

# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT0 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 1e-5
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT0 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 3e-5
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT0 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 1e-4
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT0 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 3e-4

# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCTA3 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 1e-5
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCTA3 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 3e-5
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCTA3 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 1e-4
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCTA3 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 3e-4

# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT1 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 1e-5
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT1 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 3e-5
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT1 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 1e-4
# python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT1 \
#     --master_manifest_csv ../outputs/manifests/master_split/master_manifest_paired_5fold.csv \
#     --note Phase1_log_grid_search --learning_rate 3e-4

