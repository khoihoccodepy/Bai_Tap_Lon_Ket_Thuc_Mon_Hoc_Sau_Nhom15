import os
import time
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from dataset import SpeechCommandsDataset, IDX_TO_LABEL, LABELS
from models import RawAudioM11, DSCNN2D

@torch.no_grad()
def evaluate_subset(model, loader, device):
    model.eval()
    all_preds, all_labels, all_metas, all_confs = [], [], [], []
    
    start_time = time.time()
    for waveforms, labels, metas in loader:
        waveforms = waveforms.to(device)
        outputs = model(waveforms)
        probs = torch.softmax(outputs, dim=1)
        confs, preds = probs.max(dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_confs.extend(confs.cpu().numpy())
        all_metas.extend(metas)
        
    elapsed = time.time() - start_time
    latency_ms = (elapsed / len(all_labels)) * 1000
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return acc, f1, latency_ms, np.array(all_labels), np.array(all_preds), np.array(all_confs), all_metas

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["m11", "dscnn"], required=True)
    parser.add_argument("--feature_type", type=str, default="logmel")
    parser.add_argument("--n_mels", type=int, default=64)
    parser.add_argument("--n_fft", type=int, default=512)
    parser.add_argument("--first_kernel", type=int, default=80)
    parser.add_argument("--no_input_norm", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    if args.model == "m11":
        model = RawAudioM11(first_kernel=args.first_kernel, use_input_norm=not args.no_input_norm)
    else:
        model = DSCNN2D(feature_type=args.feature_type, n_mels=args.n_mels, n_fft=args.n_fft)

    ckpt_path = f"checkpoints/{args.exp_name}_best.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model = model.to(device)

    snr_levels = [None, 20, 10, 5, 0, -5]
    snr_csv_path = f"results/snr_{args.exp_name}.csv"
    
    print(f"\n================ BÁO CÁO ĐÁNH GIÁ: {args.exp_name} ================")
    print(f"{'Mức SNR':<12} | {'Accuracy (%)':<14} | {'Macro F1 (%)':<14} | {'Latency (ms/sample)'}")
    print("-" * 65)

    with open(snr_csv_path, "w", newline="") as f_snr:
        snr_writer = csv.writer(f_snr)
        snr_writer.writerow(["snr", "accuracy", "macro_f1", "latency_ms"])

        for snr in snr_levels:
            torch.manual_seed(42)
            test_set = SpeechCommandsDataset(subset="testing", fixed_snr=snr)
            test_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=2)
            
            acc, f1, latency, y_true, y_pred, confs, metas = evaluate_subset(model, test_loader, device)
            snr_label = "Clean" if snr is None else f"{snr}dB"
            print(f"{snr_label:<12} | {acc*100:<14.2f} | {f1*100:<14.2f} | {latency:.3f} ms")
            snr_writer.writerow([snr_label, f"{acc*100:.2f}", f"{f1*100:.2f}", f"{latency:.3f}"])

            if snr is None:
                cm = confusion_matrix(y_true, y_pred)
                np.save(f"results/cm_{args.exp_name}.npy", cm)
                np.fill_diagonal(cm, 0)
                
                print("\n--- TOP 10 CẶP TỪ NHẦM LẪN NHIỀU NHẤT (CLEAN TEST) ---")
                flat_indices = np.argsort(cm.ravel())[::-1][:10]
                for idx in flat_indices:
                    true_i, pred_i = np.unravel_index(idx, cm.shape)
                    count = cm[true_i, pred_i]
                    print(f"Thật: '{LABELS[true_i]:<10}' -> Đoán nhầm thành: '{LABELS[pred_i]:<10}' ({count} mẫu)")

                err_file = f"results/errors_{args.exp_name}.csv"
                with open(err_file, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["file_path", "true_label", "pred_label", "confidence"])
                    for m, yt, yp, c in zip(metas, y_true, y_pred, confs):
                        if yt != yp:
                            writer.writerow([m, IDX_TO_LABEL[yt], IDX_TO_LABEL[yp], f"{c:.4f}"])

if __name__ == "__main__":
    main()
