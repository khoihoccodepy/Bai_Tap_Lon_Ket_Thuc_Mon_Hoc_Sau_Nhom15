# Speech Classification: Waveform-based vs. Time-Frequency Representation
Benchmark: **Google Speech Commands V2** (Train from scratch - No Pretrained Models)

## 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

## 2. Chạy toàn bộ quy trình thực nghiệm (hoặc chạy script `run_all.sh`)
```bash
bash run_all.sh
```

Hoặc chạy từng bước:
1. Huấn luyện 4 mô hình chính (Q1 & Q2):
   - `python train.py --exp_name m11_clean --model m11 --epochs 35`
   - `python train.py --exp_name dscnn_clean --model dscnn --epochs 35`
   - `python train.py --exp_name m11_noisy --model m11 --add_noise --epochs 35`
   - `python train.py --exp_name dscnn_noisy --model dscnn --add_noise --epochs 35`
2. Huấn luyện Ablation Study:
   - `python train.py --exp_name dscnn_ablation_mfcc --model dscnn --feature_type mfcc --n_mels 40 --epochs 35`
   - `python train.py --exp_name dscnn_ablation_specaug --model dscnn --add_noise --spec_aug --epochs 35`
   - `python train.py --exp_name m11_ablation_k400_nonorm --model m11 --first_kernel 400 --no_input_norm --epochs 35`
3. Đánh giá Robustness theo SNR (Q2) và xuất danh sách mẫu sai (Error Analysis):
   - Chạy `evaluate.py` cho từng thí nghiệm.
4. Vẽ toàn bộ biểu đồ đưa vào báo cáo (`figures/`):
   - `python visualize.py`
