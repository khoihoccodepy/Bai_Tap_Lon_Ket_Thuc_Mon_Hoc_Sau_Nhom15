#!/bin/bash
set -e

echo "=== BUOC 1: HUAN LUYEN 4 MO HINH CHINH (Q1 & Q2) ==="
python train.py --exp_name m11_clean --model m11 --epochs 35
python train.py --exp_name dscnn_clean --model dscnn --epochs 35
python train.py --exp_name m11_noisy --model m11 --add_noise --epochs 35
python train.py --exp_name dscnn_noisy --model dscnn --add_noise --epochs 35

echo "=== BUOC 2: HUAN LUYEN ABLATION STUDY ==="
python train.py --exp_name dscnn_ablation_mfcc --model dscnn --feature_type mfcc --n_mels 40 --epochs 35
python train.py --exp_name dscnn_ablation_specaug --model dscnn --add_noise --spec_aug --epochs 35
python train.py --exp_name m11_ablation_k400_nonorm --model m11 --first_kernel 400 --no_input_norm --epochs 35

echo "=== BUOC 3: DANH GIA ROBUSTNESS (SNR) & XUAT ERROR ANALYSIS ==="
python evaluate.py --exp_name m11_clean --model m11
python evaluate.py --exp_name dscnn_clean --model dscnn
python evaluate.py --exp_name m11_noisy --model m11
python evaluate.py --exp_name dscnn_noisy --model dscnn
python evaluate.py --exp_name dscnn_ablation_mfcc --model dscnn --feature_type mfcc --n_mels 40
python evaluate.py --exp_name dscnn_ablation_specaug --model dscnn
python evaluate.py --exp_name m11_ablation_k400_nonorm --model m11 --first_kernel 400 --no_input_norm

echo "=== BUOC 4: XUAT BIEU DO BAO CAO ==="
python visualize.py
echo "HOAN TAT TOAN BO THUC NGHIEM!"
