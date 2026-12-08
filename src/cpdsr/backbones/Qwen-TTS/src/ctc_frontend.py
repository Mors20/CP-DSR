import librosa
import numpy as np
import torch
from torch import nn


class FrozenCTCFrontend(nn.Module):
    """The exact Stage-1 WavLM-CTC feature and frame-average path used by CP-DSR."""

    def __init__(self, checkpoint: str, device: torch.device):
        super().__init__()
        from transformers import AutoModelForCTC, Wav2Vec2FeatureExtractor

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint)
        self.model = AutoModelForCTC.from_pretrained(checkpoint).to(device).eval()
        self.backbone = (
            getattr(self.model, "wavlm", None)
            or getattr(self.model, "wav2vec2", None)
            or getattr(self.model, "hubert", None)
        )
        if self.backbone is None:
            raise ValueError(f"Unsupported CTC backbone in {checkpoint}")
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.blank_id = int(self.model.config.pad_token_id)
        self.output_dim = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode_waveforms(self, waveforms: list[np.ndarray], device: torch.device):
        arrays = [np.asarray(wav, np.float32) for wav in waveforms]
        packed = self.feature_extractor(
            arrays,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        input_values = packed.input_values.to(device)
        attention_mask = packed.attention_mask.to(device)
        features = self.backbone(
            input_values, attention_mask=attention_mask
        ).last_hidden_state
        logits = self.model.lm_head(features)
        labels = logits.argmax(dim=-1)
        valid_lengths = self.model._get_feat_extract_output_lengths(
            attention_mask.sum(dim=-1)
        ).long().tolist()
        return [
            frame_average(
                features[index], labels[index], valid_lengths[index], self.blank_id
            )
            for index in range(features.shape[0])
        ]

    def encode_files(self, paths: list[str], device: torch.device):
        waveforms = [librosa.load(path, sr=16000, mono=True)[0] for path in paths]
        return self.encode_waveforms(waveforms, device)


def frame_average(
    features: torch.Tensor,
    labels: torch.Tensor,
    valid_length: int,
    blank_id: int,
) -> torch.Tensor:
    """Collapse equal CTC argmax runs, average their hidden states, and drop blanks."""
    features = features[:valid_length]
    labels = labels[:valid_length].tolist()
    vectors = []
    start = 0
    for end in range(1, len(labels) + 1):
        if end == len(labels) or labels[end] != labels[start]:
            if labels[start] != blank_id:
                vectors.append(features[start:end].mean(dim=0))
            start = end
    return torch.stack(vectors) if vectors else features.mean(dim=0, keepdim=True)


class AudioEncoder(nn.Module):
    """CP-DSR's trainable connector, with only the backbone output width changed."""

    def __init__(
        self,
        input_dim: int = 1024,
        model_dim: int = 512,
        layers: int = 4,
        heads: int = 8,
        ffn_dim: int = 2048,
        output_dim: int = 1024,
        dropout: float = 0.1,
        max_length: int = 4096,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_projection = nn.Linear(model_dim, output_dim)

        positions = torch.arange(max_length).unsqueeze(1).float()
        scales = torch.exp(
            torch.arange(0, model_dim, 2).float()
            * (-np.log(10000.0) / model_dim)
        )
        encoding = torch.zeros(max_length, model_dim)
        encoding[:, 0::2] = torch.sin(positions * scales)
        encoding[:, 1::2] = torch.cos(positions * scales)
        self.register_buffer("position_encoding", encoding, persistent=False)

    def forward(self, values: torch.Tensor, padding_mask: torch.Tensor):
        hidden = self.input_projection(values)
        hidden = hidden + self.position_encoding[: hidden.shape[1]].to(hidden.dtype)
        hidden = self.encoder(hidden, src_key_padding_mask=padding_mask)
        return self.output_projection(hidden)

    def encode_list(self, features: list[torch.Tensor]):
        lengths = [item.shape[0] for item in features]
        maximum = max(lengths)
        values = features[0].new_zeros(len(features), maximum, features[0].shape[-1])
        padding_mask = torch.ones(
            len(features), maximum, dtype=torch.bool, device=features[0].device
        )
        for index, item in enumerate(features):
            values[index, : item.shape[0]] = item
            padding_mask[index, : item.shape[0]] = False
        encoded = self(values, padding_mask)
        return [encoded[index, :length] for index, length in enumerate(lengths)]
