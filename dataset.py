import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset

LABELS = [
    'backward', 'bed', 'bird', 'cat', 'dog', 'down', 'eight', 'five', 'follow',
    'forward', 'four', 'go', 'happy', 'house', 'learn', 'left', 'marvin', 'nine',
    'no', 'off', 'on', 'one', 'right', 'seven', 'sheila', 'six', 'stop', 'three',
    'tree', 'two', 'up', 'visual', 'wow', 'yes', 'zero'
]
LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}
IDX_TO_LABEL = {i: label for i, label in enumerate(LABELS)}

class SpeechCommandsDataset(Dataset):
    def __init__(self, root="./data", subset="training", add_noise=False, snr_range=(0, 20), fixed_snr=None):
        self.subset = subset
        self.add_noise = add_noise
        self.snr_range = snr_range
        self.fixed_snr = fixed_snr
        self.sample_rate = 16000
        self.num_samples = 16000

        os.makedirs(root, exist_ok=True)
        self.dataset = torchaudio.datasets.SPEECHCOMMANDS(root=root, download=True, subset=subset)
        
        noise_dir = os.path.join(root, "SpeechCommands", "speech_commands_v0.02", "_background_noise_")
        self.noises = []
        if os.path.exists(noise_dir):
            for fname in sorted(os.listdir(noise_dir)):
                if fname.endswith(".wav"):
                    wav, sr = torchaudio.load(os.path.join(noise_dir, fname))
                    if sr != self.sample_rate:
                        wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
                    # Tách đôi file nhiễu để tránh rò rỉ dữ liệu giữa Train và Test
                    half = wav.shape[1] // 2
                    if subset == "training":
                        self.noises.append(wav[:, :half])
                    else:
                        self.noises.append(wav[:, half:])

    def _pad_or_truncate(self, waveform):
        length = waveform.shape[1]
        if length < self.num_samples:
            waveform = torch.nn.functional.pad(waveform, (0, self.num_samples - length))
        elif length > self.num_samples:
            waveform = waveform[:, :self.num_samples]
        return waveform

    def _mix_noise(self, waveform, snr_db):
        if not self.noises:
            return waveform
        noise = random.choice(self.noises)
        if noise.shape[1] > self.num_samples:
            start = random.randint(0, noise.shape[1] - self.num_samples)
            noise_clip = noise[:, start:start + self.num_samples]
        else:
            noise_clip = self._pad_or_truncate(noise)

        sig_power = waveform.norm(p=2)
        noise_power = noise_clip.norm(p=2)
        
        if noise_power > 0 and sig_power > 0:
            snr = 10 ** (snr_db / 20.0)
            scale = sig_power / (snr * noise_power)
            waveform = torch.clamp(waveform + scale * noise_clip, -1.0, 1.0)
        return waveform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        waveform, sr, label, speaker_id, utterance_number = self.dataset[idx]
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
            
        waveform = self._pad_or_truncate(waveform)

        if self.fixed_snr is not None:
            waveform = self._mix_noise(waveform, self.fixed_snr)
        elif self.add_noise and random.random() < 0.8:
            snr_db = random.uniform(self.snr_range[0], self.snr_range[1])
            waveform = self._mix_noise(waveform, snr_db)

        label_idx = LABEL_TO_IDX[label]
        rel_path = f"{label}/{speaker_id}_nohash_{utterance_number}.wav"
        return waveform, label_idx, rel_path
