#!/usr/bin/env python3
"""Continuous CTC conditioning for the official Amphion VALL-E V2 backbone."""

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)


from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from official_amphion.valle_ar import ValleAR
from official_amphion.valle_nar import ValleNAR


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=2, alpha=8, dropout=0.0):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.scale = float(alpha) / int(rank)
        self.dropout = nn.Dropout(float(dropout))
        self.a = nn.Linear(base.in_features, int(rank), bias=False)
        self.b = nn.Linear(int(rank), base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=5**0.5)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(self.dropout(x))) * self.scale


def inject_lora(module, rank=2, alpha=8, dropout=0.0):
    """Inject rank-2 LoRA into every Llama attention projection."""
    replaced = []
    for name, child in list(module.named_modules()):
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = getattr(child, proj_name, None)
            if not isinstance(projection, nn.Linear):
                continue
            wrapped = LoRALinear(projection, rank, alpha, dropout)
            wrapped.to(device=projection.weight.device, dtype=projection.weight.dtype)
            setattr(child, proj_name, wrapped)
            replaced.append(f"{name}.{proj_name}")
    return replaced


def trainable_state_dict(module):
    names = {name for name, param in module.named_parameters() if param.requires_grad}
    return {name: value.detach().cpu() for name, value in module.state_dict().items() if name in names}


@dataclass
class LossOutput:
    loss: torch.Tensor
    accuracy: float
    count: int
    prediction_hidden: Optional[torch.Tensor] = None


class ValleCTCBackbone(nn.Module):
    """VALL-E with continuous CTC features in both native phone-condition streams."""

    def __init__(self, ar_checkpoint, nar_checkpoint, input_dim=896, lora_rank=2):
        super().__init__()
        common = dict(
            phone_vocab_size=300,
            target_vocab_size=1024,
            pad_token_id=1324,
            bos_target_id=1325,
            eos_target_id=1326,
            bos_phone_id=1327,
            eos_phone_id=1328,
            bos_prompt_id=1329,
            eos_prompt_id=1330,
            num_hidden_layers=16,
        )
        self.ar = ValleAR(**common)
        self.nar = ValleNAR(**common)
        self.ar.load_state_dict(_cpdsr_checkpoint_load(ar_checkpoint, map_location="cpu"), strict=True)
        self.nar.load_state_dict(_cpdsr_checkpoint_load(nar_checkpoint, map_location="cpu"), strict=True)
        for param in self.ar.parameters():
            param.requires_grad = False
        for param in self.nar.parameters():
            param.requires_grad = False
        self.ar_lora_names = (
            inject_lora(self.ar, rank=lora_rank, alpha=8) if lora_rank > 0 else []
        )
        self.nar_lora_names = (
            inject_lora(self.nar, rank=lora_rank, alpha=8) if lora_rank > 0 else []
        )
        hidden = int(self.ar.config.hidden_size)
        self.ar_adapter = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden))
        self.nar_adapter = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden))

    @property
    def hidden_size(self):
        return int(self.ar.config.hidden_size)

    def _ar_phone_prefix(self, continuous, continuous_mask):
        continuous = self.ar_adapter(continuous)
        embedding = self.ar.model.model.embed_tokens
        batch = continuous.shape[0]
        bos = embedding(
            torch.full((batch, 1), self.ar.bos_phone_id, device=continuous.device)
        )
        eos = embedding(
            torch.full((batch, 1), self.ar.eos_phone_id, device=continuous.device)
        )
        prefix = torch.cat([bos, continuous, eos], dim=1)
        mask = F.pad(continuous_mask.long(), (1, 1), value=1)
        return prefix, mask

    def ar_loss(self, continuous, continuous_mask, prompt_codes, target_codes):
        """AR loss only on target RVQ-0 continuation, never on prompt codes."""
        phone, phone_mask = self._ar_phone_prefix(continuous, continuous_mask)
        batch = continuous.shape[0]
        prompt = prompt_codes[0].long()
        target = target_codes[0].long()
        bos = torch.full((batch, 1), self.ar.bos_target_id, device=target.device)
        eos = torch.full((batch, 1), self.ar.eos_target_id, device=target.device)
        acoustic_ids = torch.cat([bos, prompt, target, eos], dim=1)
        acoustic = self.ar.model.model.embed_tokens(acoustic_ids)
        inputs = torch.cat([phone, acoustic], dim=1)
        attention = torch.cat(
            [phone_mask, torch.ones_like(acoustic_ids, dtype=torch.long)], dim=1
        )
        labels = torch.full(attention.shape, -100, dtype=torch.long, device=target.device)
        target_start = phone.shape[1] + 1 + prompt.shape[1]
        labels[:, target_start : target_start + target.shape[1]] = target
        labels[:, target_start + target.shape[1]] = self.ar.eos_target_id
        outputs = self.ar.model.model(
            inputs_embeds=inputs,
            attention_mask=attention,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        logits = self.ar.model.lm_head(outputs.last_hidden_state)
        shift_logits = logits[:, :-1].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )
        valid = shift_labels.ne(-100)
        correct = (shift_logits.argmax(-1).eq(shift_labels) & valid).sum().item()
        count = int(valid.sum().item())
        # Hidden states that predict the target codes, aligned at target-code rate.
        pred_start = target_start - 1
        prediction_hidden = outputs.last_hidden_state[
            :, pred_start : pred_start + target.shape[1]
        ]
        return LossOutput(loss, correct / max(count, 1), count, prediction_hidden)

    def nar_loss(
        self,
        continuous,
        continuous_mask,
        prompt_codes,
        target_codes,
        quantization_layer=None,
    ):
        if quantization_layer is None:
            quantization_layer = int(torch.randint(1, 8, (1,)).item())
        condition = self.nar_adapter(continuous)
        prompt_embedding = self.nar.prompt_embedder(prompt_codes.long())
        target_previous = target_codes[:quantization_layer].long()
        target_embedding = self.nar.prompt_embedder(target_previous)
        inputs = torch.cat([condition, prompt_embedding, target_embedding], dim=1)
        attention = torch.cat(
            [
                continuous_mask.long(),
                torch.ones(prompt_embedding.shape[:2], device=inputs.device, dtype=torch.long),
                torch.ones(target_embedding.shape[:2], device=inputs.device, dtype=torch.long),
            ],
            dim=1,
        )
        labels = torch.full(attention.shape, -100, dtype=torch.long, device=inputs.device)
        labels[:, -target_embedding.shape[1] :] = target_codes[quantization_layer]
        output = self.nar.model(
            cond=torch.tensor(quantization_layer, device=inputs.device, dtype=torch.long),
            input_ids=inputs,
            prediction_target=labels,
            attention_mask=attention,
            return_dict=True,
        )
        logits = output.logits[:, -target_embedding.shape[1] :]
        target = target_codes[quantization_layer]
        accuracy = float(logits.argmax(-1).eq(target).float().mean().item())
        return LossOutput(output.loss, accuracy, int(target.numel()))

    @torch.no_grad()
    def generate_ar(
        self,
        continuous,
        continuous_mask,
        prompt_codes,
        max_new_tokens=1200,
        min_new_tokens=1,
        temperature=1.0,
        top_k=100,
    ):
        phone, phone_mask = self._ar_phone_prefix(continuous, continuous_mask)
        batch = continuous.shape[0]
        assert batch == 1, "sampling currently requires batch size one"
        bos = torch.full((1, 1), self.ar.bos_target_id, device=continuous.device)
        prefix_ids = torch.cat([bos, prompt_codes[0].long()], dim=1)
        inputs = torch.cat([phone, self.ar.model.model.embed_tokens(prefix_ids)], dim=1)
        attention = torch.cat(
            [phone_mask, torch.ones_like(prefix_ids, dtype=torch.long)], dim=1
        )
        generated = []
        past = None
        for step in range(int(max_new_tokens)):
            if past is None:
                output = self.ar.model.model(
                    inputs_embeds=inputs,
                    attention_mask=attention,
                    use_cache=True,
                    return_dict=True,
                )
            else:
                output = self.ar.model.model(
                    inputs_embeds=inputs[:, -1:],
                    attention_mask=attention,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
            past = output.past_key_values
            logits = self.ar.model.lm_head(output.last_hidden_state[:, -1]).float()
            allowed = torch.full_like(logits, float("-inf"))
            allowed[:, : self.ar.target_vocab_size] = logits[:, : self.ar.target_vocab_size]
            allowed[:, self.ar.eos_target_id] = logits[:, self.ar.eos_target_id]
            if step < int(min_new_tokens):
                allowed[:, self.ar.eos_target_id] = float("-inf")
            if temperature <= 0:
                token = allowed.argmax(-1)
            else:
                k = min(int(top_k), allowed.shape[-1])
                values, indices = allowed.topk(k, dim=-1)
                probs = F.softmax(values / float(temperature), dim=-1)
                token = indices.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)
            if int(token.item()) == self.ar.eos_target_id:
                break
            generated.append(token)
            inputs = self.ar.model.model.embed_tokens(token[:, None])
            attention = F.pad(attention, (0, 1), value=1)
        if not generated:
            return torch.zeros((1, 1), device=continuous.device, dtype=torch.long)
        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def generate_nar(self, continuous, continuous_mask, prompt_codes, rvq0):
        condition = self.nar_adapter(continuous)
        output_codes = rvq0.unsqueeze(0).expand(8, -1, -1).clone()
        prompt_embedding = self.nar.prompt_embedder(prompt_codes.long())
        for level in range(1, 8):
            target_embedding = self.nar.prompt_embedder(output_codes[:level])
            inputs = torch.cat([condition, prompt_embedding, target_embedding], dim=1)
            attention = torch.cat(
                [
                    continuous_mask.long(),
                    torch.ones(prompt_embedding.shape[:2], device=inputs.device, dtype=torch.long),
                    torch.ones(target_embedding.shape[:2], device=inputs.device, dtype=torch.long),
                ],
                dim=1,
            )
            model_output = self.nar.model(
                cond=torch.tensor(level, device=inputs.device, dtype=torch.long),
                input_ids=inputs,
                attention_mask=attention,
                return_dict=True,
            )
            logits = model_output.logits[:, -target_embedding.shape[1] :]
            output_codes[level] = logits.argmax(-1)
        return output_codes
