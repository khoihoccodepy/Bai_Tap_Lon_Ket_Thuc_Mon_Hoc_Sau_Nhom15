import torch
import torch.nn as nn
import torchaudio

# =====================================================================
# BASELINE 1: WAVEFORM-BASED (M11 1D-CNN - Train from scratch)
# =====================================================================
class Conv1DBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class RawAudioM11(nn.Module):
    def __init__(self, num_classes=35, first_kernel=80, first_stride=4, use_input_norm=True):
        super().__init__()
        self.input_norm = nn.InstanceNorm1d(1) if use_input_norm else nn.Identity()
        self.conv1 = Conv1DBlock(1, 64, kernel_size=first_kernel, stride=first_stride, padding=first_kernel // 2)
        self.pool1 = nn.MaxPool1d(4)
        
        self.layer1 = nn.Sequential(Conv1DBlock(64, 64), Conv1DBlock(64, 64), nn.MaxPool1d(4))
        self.layer2 = nn.Sequential(Conv1DBlock(64, 128), Conv1DBlock(128, 128), nn.MaxPool1d(4))
        self.layer3 = nn.Sequential(Conv1DBlock(128, 256), Conv1DBlock(256, 256), nn.MaxPool1d(4))
        self.layer4 = nn.Sequential(Conv1DBlock(256, 256), Conv1DBlock(256, 256))
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.input_norm(x)
        x = self.pool1(self.conv1(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)


# =====================================================================
# BASELINE 2: TIME-FREQUENCY REPRESENTATION (Log-Mel / MFCC + DSCNN)
# =====================================================================
class DSConv2DBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class DSCNN2D(nn.Module):
    def __init__(self, num_classes=35, feature_type="logmel", n_mels=64, n_fft=512, spec_aug=False):
        super().__init__()
        self.feature_type = feature_type
        self.spec_aug = spec_aug
        hop_length = n_fft // 2

        if feature_type == "logmel":
            self.extractor = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
            )
            self.to_db = torchaudio.transforms.AmplitudeToDB()
        elif feature_type == "mfcc":
            self.extractor = torchaudio.transforms.MFCC(
                sample_rate=16000, n_mfcc=n_mels,
                melkwargs={"n_fft": n_fft, "hop_length": hop_length, "n_mels": 64}
            )

        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=10)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=15)

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 128, kernel_size=(3, 3), stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.blocks = nn.Sequential(
            DSConv2DBlock(128, 128, stride=1),
            DSConv2DBlock(128, 192, stride=2),
            DSConv2DBlock(192, 192, stride=1),
            DSConv2DBlock(192, 256, stride=2),
            DSConv2DBlock(256, 256, stride=1),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        with torch.no_grad():
            feat = self.extractor(x)
            if self.feature_type == "logmel":
                feat = self.to_db(feat)
            feat = (feat - feat.mean(dim=(-2, -1), keepdim=True)) / (feat.std(dim=(-2, -1), keepdim=True) + 1e-6)
            
            if self.training and self.spec_aug:
                feat = self.freq_mask(feat)
                feat = self.time_mask(feat)

        out = self.conv1(feat)
        out = self.blocks(out)
        out = self.avgpool(out).flatten(1)
        out = self.dropout(out)
        return self.fc(out)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
