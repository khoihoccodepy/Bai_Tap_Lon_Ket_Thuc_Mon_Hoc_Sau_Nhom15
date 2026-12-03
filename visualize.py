import os
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchaudio

os.makedirs("figures", exist_ok=True)

# 1. Biểu đồ trả lời Q1: Tốc độ hội tụ
def plot_q1_convergence():
    plt.figure(figsize=(8, 5))
    for exp, label, style in [
        ("m11_clean", "Waveform-based (M11 1D-CNN)", "--o"),
        ("dscnn_clean", "Time-Frequency (DSCNN Log-Mel)", "-s")
    ]:
        path = f"logs/{exp}_history.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            plt.plot(df["epoch"], df["val_acc"] * 100, style, markersize=4, label=label)

    plt.title("Q1: Tốc độ hội tụ trên tập Validation (Train from scratch)")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/q1_convergence.png", dpi=300)
    plt.close()
    print("Đã xuất figures/q1_convergence.png")

# 2. Biểu đồ trả lời Q2: Robustness dưới các mức SNR
def plot_q2_robustness():
    plt.figure(figsize=(9, 5))
    configs = [
        ("m11_clean", "M11 (Clean-trained)", "--^"),
        ("m11_noisy", "M11 (Noise-augmented)", "-^"),
        ("dscnn_clean", "DSCNN Log-Mel (Clean-trained)", "--o"),
        ("dscnn_noisy", "DSCNN Log-Mel (Noise-augmented)", "-o")
    ]
    for exp, label, style in configs:
        path = f"results/snr_{exp}.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            plt.plot(df["snr"], df["accuracy"], style, linewidth=2, label=label)

    plt.title("Q2: Độ bền vững (Robustness) dưới các mức nhiễu SNR khác nhau")
    plt.xlabel("Mức tín hiệu trên nhiễu (SNR)")
    plt.ylabel("Test Accuracy (%)")
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/q2_snr_robustness.png", dpi=300)
    plt.close()
    print("Đã xuất figures/q2_snr_robustness.png")

# 3. Trực quan hóa Error Analysis: Tìm mẫu M11 đúng nhưng DSCNN sai (và ngược lại)
def plot_error_comparison():
    p_m11 = "results/errors_m11_clean.csv"
    p_dscnn = "results/errors_dscnn_clean.csv"
    if not (os.path.exists(p_m11) and os.path.exists(p_dscnn)):
        return

    err_m11 = pd.read_csv(p_m11)
    err_dscnn = pd.read_csv(p_dscnn)

    # Tìm mẫu DSCNN đoán sai nhưng M11 đoán đúng
    m11_wins = err_dscnn[~err_dscnn["file_path"].isin(err_m11["file_path"])]
    if len(m11_wins) > 0:
        sample = m11_wins.iloc[0]
        wav_path = os.path.join("./data/SpeechCommands/speech_commands_v0.02", sample["file_path"])
        if os.path.exists(wav_path):
            wav, sr = torchaudio.load(wav_path)
            mel = torchaudio.transforms.AmplitudeToDB()(
                torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=512, n_mels=64)(wav)
            )
            fig, axes = plt.subplots(2, 1, figsize=(8, 6))
            axes[0].plot(wav[0].numpy())
            axes[0].set_title(f"Mẫu: {sample['file_path']} | Nhãn thật: '{sample['true_label']}' | M11: ĐÚNG vs DSCNN: '{sample['pred_label']}'")
            axes[0].set_ylabel("Amplitude")

            im = axes[1].imshow(mel[0].numpy(), aspect="auto", origin="lower", cmap="magma")
            axes[1].set_ylabel("Mel Bins")
            axes[1].set_xlabel("Time Frames")
            fig.colorbar(im, ax=axes[1], format="%+2.0f dB")
            plt.tight_layout()
            plt.savefig("figures/error_analysis_sample.png", dpi=300)
            plt.close()
            print(f"Đã xuất figures/error_analysis_sample.png (Mẫu lỗi: {sample['file_path']})")

if __name__ == "__main__":
    plot_q1_convergence()
    plot_q2_robustness()
    plot_error_comparison()
