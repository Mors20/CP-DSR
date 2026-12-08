from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence


LOWER_CTC_CHARS = " abcdefghijklmnopqrstuvwxyz'"
LOWER_CTC_C2I = {char: index for index, char in enumerate(LOWER_CTC_CHARS)}
LOWER_CTC_BLANK = len(LOWER_CTC_CHARS)
LOWER_CTC_VOCAB = len(LOWER_CTC_CHARS) + 1


def decode_generated_with_prompt(speech_tokenizer, prompt_codes, generated_codes):
    """Use Qwen3-TTS's official voice-clone codec decode and prompt trim."""
    if isinstance(generated_codes, torch.Tensor):
        generated_codes = [generated_codes]
    combined = [
        torch.cat([prompt_codes.to(codes.device), codes], dim=0)
        for codes in generated_codes
    ]
    waveforms, sample_rate = speech_tokenizer.decode(
        [{"audio_codes": codes} for codes in combined]
    )
    prompt_frames = int(prompt_codes.shape[0])
    outputs = []
    for waveform, codes in zip(waveforms, combined):
        cut = int(prompt_frames / max(int(codes.shape[0]), 1) * waveform.shape[0])
        outputs.append(waveform[cut:])
    return outputs, sample_rate


class LoRALinear(nn.Module):
    """Minimal LoRA wrapper matching the original CP-DSR CosyVoice branch."""

    def __init__(self, base, rank=2, alpha=8, dropout=0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear requires nn.Linear, got {type(base)}")
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.scale = float(alpha) / int(rank)
        self.drop = nn.Dropout(dropout)
        self.A = nn.Linear(base.in_features, rank, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype
        )
        self.B = nn.Linear(rank, base.out_features, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype
        )
        nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.B(self.A(self.drop(inputs))) * self.scale


def inject_attention_lora(
    module, rank=2, alpha=8, dropout=0.0, targets=("q_proj", "k_proj", "v_proj", "o_proj")
):
    """Freeze a module and inject LoRA into all matching attention projections."""
    for parameter in module.parameters():
        parameter.requires_grad = False
    adapters = []
    target_set = set(targets)
    for child in module.modules():
        for name, value in list(child.named_children()):
            if name in target_set and isinstance(value, nn.Linear):
                adapter = LoRALinear(value, rank=rank, alpha=alpha, dropout=dropout)
                setattr(child, name, adapter)
                adapters.append(adapter)
    if not adapters:
        raise RuntimeError("No attention projections matched for LoRA injection")
    return adapters


def trainable_state_dict(module):
    trainable = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
    return {name: value for name, value in module.state_dict().items() if name in trainable}


def lora_state_dict(module):
    """All LoRA A/B weights, including currently frozen adapters."""
    return {
        name: value
        for name, value in module.state_dict().items()
        if name.endswith(".A.weight") or name.endswith(".B.weight")
    }


def top_k_top_p_filter(logits, top_k=0, top_p=1.0):
    """Nucleus/top-k filter along the last vocabulary dimension."""
    output = logits.clone()
    vocabulary = int(output.shape[-1])
    if top_k and int(top_k) > 0 and int(top_k) < vocabulary:
        threshold = output.topk(int(top_k), dim=-1).values[..., -1:].clone()
        output = output.masked_fill(output < threshold, float("-inf"))
    if float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(output, descending=True, dim=-1)
        cumulative = sorted_logits.softmax(-1).cumsum(-1)
        remove = cumulative > float(top_p)
        remove = remove.clone()
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        output = torch.full_like(output, float("-inf")).scatter(
            -1, sorted_indices, sorted_logits
        )
    return output


def sampling_log_probs(logits, temperature, top_k, top_p, suppress_ids=None):
    """Behavior-policy log-probs shared by Stage3 rollout and replay."""
    filtered = logits.float() / max(float(temperature), 1e-6)
    if suppress_ids:
        filtered = filtered.clone()
        filtered[..., list(suppress_ids)] = float("-inf")
    filtered = top_k_top_p_filter(filtered, top_k=top_k, top_p=top_p)
    return filtered.log_softmax(dim=-1)


def lower_ctc_ids(text):
    return [LOWER_CTC_C2I[c] for c in str(text).lower() if c in LOWER_CTC_C2I]


class GenCTCHead(nn.Module):
    def __init__(self, dim, upsample_factor=2):
        super().__init__()
        self.upsample_factor = int(upsample_factor)
        if self.upsample_factor < 1:
            raise ValueError("upsample_factor must be positive")
        self.proj = nn.Linear(
            dim, LOWER_CTC_VOCAB * self.upsample_factor
        )

    def forward(self, hidden):
        logits = self.proj(hidden)
        return logits.unflatten(-1, (self.upsample_factor, LOWER_CTC_VOCAB)).flatten(
            -3, -2
        )


def generation_ctc_loss(head, hidden_sequences, texts):
    sequences = []
    targets = []
    input_lengths = []
    for hidden, text in zip(hidden_sequences, texts):
        ids = lower_ctc_ids(text)
        minimum_steps = len(ids) + sum(
            left == right for left, right in zip(ids, ids[1:])
        )
        available_steps = int(hidden.shape[0]) * head.upsample_factor
        if available_steps < minimum_steps or not ids:
            continue
        sequences.append(hidden)
        targets.append(ids)
        input_lengths.append(available_steps)
    if not sequences:
        return hidden_sequences[0].sum() * 0.0
    padded = pad_sequence(sequences, batch_first=True)
    log_probs = head(padded).float().log_softmax(-1).transpose(0, 1)
    device = padded.device
    return F.ctc_loss(
        log_probs,
        torch.tensor(
            [token for target in targets for token in target],
            dtype=torch.long,
            device=device,
        ),
        torch.tensor(input_lengths, dtype=torch.long, device=device),
        torch.tensor(
            [len(target) for target in targets], dtype=torch.long, device=device
        ),
        blank=LOWER_CTC_BLANK,
        reduction="mean",
        zero_infinity=True,
    )


def aligned_predictor_cross_entropy(logits: torch.Tensor, targets: torch.Tensor):
    """Score CB1-15 logits against the same codebook positions without LM shift."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"Predictor shape mismatch: logits={tuple(logits.shape)}, "
            f"targets={tuple(targets.shape)}"
        )
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
    )


@dataclass
class SequenceBatch:
    embeddings: torch.Tensor
    attention_mask: torch.Tensor
    next_labels: torch.Tensor
    predictor_positions: list[torch.Tensor]
    target_codes: list[torch.Tensor]


class CTCConditionedQwen(nn.Module):
    """Qwen3-TTS Talker conditioned by CTC-compressed continuous speech features."""

    def __init__(self, qwen_model: nn.Module, audio_encoder: nn.Module, role_ids):
        super().__init__()
        self.qwen = qwen_model
        self.talker = qwen_model.talker
        self.audio_encoder = audio_encoder
        self.register_buffer(
            "role_ids", torch.as_tensor(role_ids, dtype=torch.long), persistent=True
        )

    def _text_embed(self, ids: torch.Tensor):
        return self.talker.text_projection(self.talker.get_text_embeddings()(ids))

    def _codec_frame_embed(self, codes: torch.Tensor):
        pieces = [self.talker.get_input_embeddings()(codes[:, :1])]
        for group in range(1, self.talker.config.num_code_groups):
            pieces.append(
                self.talker.code_predictor.get_input_embeddings()[group - 1](
                    codes[:, group : group + 1]
                )
            )
        return torch.cat(pieces, dim=1).sum(dim=1)

    def _build_context(
        self,
        prompt_condition: torch.Tensor | None,
        source_condition: torch.Tensor,
        prompt_codes: torch.Tensor | None,
        speaker_embedding: torch.Tensor,
    ):
        device = source_condition.device
        dtype = source_condition.dtype
        config = self.qwen.config
        talker_config = self.talker.config

        if (prompt_condition is None) != (prompt_codes is None):
            raise ValueError(
                "prompt_condition and prompt_codes must both be present or absent"
            )

        # Keep the same tensor shapes and operation order as Qwen3-TTS's
        # official non-streaming ICL/x-vector-only paths. Only the text-
        # embedding span is replaced by CP-DSR's continuous conditions.
        role = self.talker.text_projection(
            self.talker.get_text_embeddings()(
                self.role_ids.view(1, -1).to(device)
            )
        )
        tts_bos, tts_eos, tts_pad = self.talker.text_projection(
            self.talker.get_text_embeddings()(
                torch.tensor(
                    [[
                        config.tts_bos_token_id,
                        config.tts_eos_token_id,
                        config.tts_pad_token_id,
                    ]],
                    device=device,
                    dtype=self.role_ids.dtype,
                )
            )
        ).chunk(3, dim=1)

        codec_prefill = self.talker.get_input_embeddings()(
            torch.tensor(
                [[
                    talker_config.codec_nothink_id,
                    talker_config.codec_think_bos_id,
                    talker_config.codec_think_eos_id,
                ]],
                device=device,
                dtype=self.role_ids.dtype,
            )
        )
        codec_tail = self.talker.get_input_embeddings()(
            torch.tensor(
                [[talker_config.codec_pad_id, talker_config.codec_bos_id]],
                device=device,
                dtype=self.role_ids.dtype,
            )
        )
        codec_input = torch.cat(
            [codec_prefill, speaker_embedding.view(1, 1, -1), codec_tail],
            dim=1,
        )
        prefix = torch.cat(
            [
                role,
                torch.cat(
                    [
                        tts_pad.expand(-1, codec_input.shape[1] - 2, -1),
                        tts_bos,
                    ],
                    dim=1,
                )
                + codec_input[:, :-1],
            ],
            dim=1,
        )

        text_condition = source_condition
        if prompt_condition is not None:
            text_condition = torch.cat([prompt_condition, source_condition], dim=0)
        condition = torch.cat([text_condition.unsqueeze(0), tts_eos], dim=1)
        condition = condition + self.talker.get_input_embeddings()(
            torch.tensor(
                [[talker_config.codec_pad_id] * condition.shape[1]],
                device=device,
                dtype=self.role_ids.dtype,
            )
        )

        if prompt_codes is None:
            prompt_codec = codec_tail[:, 1:2]
        else:
            prompt_codec = self._codec_frame_embed(prompt_codes).unsqueeze(0)
            prompt_codec = torch.cat([codec_tail[:, 1:2], prompt_codec], dim=1)
        prompt_codec = prompt_codec + tts_pad
        context = torch.cat([prefix, condition, prompt_codec], dim=1)
        return context[0].to(dtype), tts_pad.to(dtype)

    def build_one(
        self,
        prompt_condition: torch.Tensor,
        source_condition: torch.Tensor,
        prompt_codes: torch.Tensor,
        target_codes: torch.Tensor,
        speaker_embedding: torch.Tensor,
    ):
        device = source_condition.device
        context, tts_pad = self._build_context(
            prompt_condition,
            source_condition,
            prompt_codes,
            speaker_embedding,
        )
        target_codec = self._codec_frame_embed(target_codes) + tts_pad[0, 0]
        eos_embed = (
            tts_pad[0, 0]
            + self.talker.get_input_embeddings()(
                torch.tensor(
                    self.talker.config.codec_eos_token_id,
                    device=source_condition.device,
                )
            )
        ).view(1, -1)
        embeddings = torch.cat([context, target_codec, eos_embed], dim=0)
        target_start = context.shape[0]
        labels = torch.full(
            (embeddings.shape[0],), -100, dtype=torch.long, device=device
        )
        labels[target_start : target_start + target_codes.shape[0]] = target_codes[:, 0]
        labels[target_start + target_codes.shape[0]] = (
            self.talker.config.codec_eos_token_id
        )
        predictor_positions = torch.arange(
            target_start - 1,
            target_start - 1 + target_codes.shape[0],
            device=device,
        )
        return embeddings, labels, predictor_positions

    @torch.inference_mode()
    def generate_one(
        self,
        prompt_condition: torch.Tensor,
        source_condition: torch.Tensor,
        prompt_codes: torch.Tensor,
        speaker_embedding: torch.Tensor,
        max_new_tokens: int = 1024,
        do_sample: bool = False,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
    ):
        context, tts_pad = self._build_context(
            prompt_condition,
            source_condition,
            prompt_codes,
            speaker_embedding,
        )
        result = self.talker.generate(
            inputs_embeds=context.unsqueeze(0),
            attention_mask=torch.ones(
                1, context.shape[0], dtype=torch.long, device=context.device
            ),
            trailing_text_hidden=tts_pad,
            tts_pad_embed=tts_pad,
            max_new_tokens=max_new_tokens,
            min_new_tokens=2,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            subtalker_dosample=do_sample,
            subtalker_top_k=top_k,
            subtalker_top_p=top_p,
            subtalker_temperature=temperature,
            eos_token_id=self.talker.config.codec_eos_token_id,
            repetition_penalty=repetition_penalty,
            suppress_tokens=[
                token
                for token in range(
                    self.talker.config.vocab_size - 1024,
                    self.talker.config.vocab_size,
                )
                if token != self.talker.config.codec_eos_token_id
            ],
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        generated = torch.stack(
            [state[-1] for state in result.hidden_states if state[-1] is not None],
            dim=1,
        )[0]
        stop = generated[:, 0].eq(self.talker.config.codec_eos_token_id)
        if stop.any():
            generated = generated[: int(stop.int().argmax())]
        return generated

    def collate_sequences(
        self,
        prompt_conditions,
        source_conditions,
        prompt_codes,
        target_codes,
        speaker_embeddings,
    ):
        rows = [
            self.build_one(pc, sc, prc, tc, spk)
            for pc, sc, prc, tc, spk in zip(
                prompt_conditions,
                source_conditions,
                prompt_codes,
                target_codes,
                speaker_embeddings,
            )
        ]
        maximum = max(item[0].shape[0] for item in rows)
        hidden = rows[0][0].shape[-1]
        batch_size = len(rows)
        embeddings = rows[0][0].new_zeros(batch_size, maximum, hidden)
        labels = torch.full(
            (batch_size, maximum), -100, dtype=torch.long, device=embeddings.device
        )
        attention = torch.zeros(
            batch_size, maximum, dtype=torch.long, device=embeddings.device
        )
        positions = []
        for index, (row_embeddings, row_labels, row_positions) in enumerate(rows):
            length = row_embeddings.shape[0]
            embeddings[index, :length] = row_embeddings
            labels[index, :length] = row_labels
            attention[index, :length] = 1
            positions.append(row_positions)
        return SequenceBatch(
            embeddings=embeddings,
            attention_mask=attention,
            next_labels=labels,
            predictor_positions=positions,
            target_codes=target_codes,
        )

    def forward_batch(
        self,
        batch: SequenceBatch,
        residual_weight: float = 0.3,
        gen_ctc_head=None,
        texts=None,
        gen_ctc_weight: float = 0.0,
    ):
        # Drop EOS input. Each logit at p is supervised with the token at p+1.
        outputs = self.talker(
            inputs_embeds=batch.embeddings[:, :-1],
            attention_mask=batch.attention_mask[:, :-1],
            output_hidden_states=True,
            use_cache=False,
        )
        logits = outputs.logits
        labels = batch.next_labels[:, 1:]
        talker_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )

        final_hidden = outputs.hidden_states[0][-1]
        predictor_hidden = []
        predictor_codes = []
        for index, positions in enumerate(batch.predictor_positions):
            predictor_hidden.append(final_hidden[index, positions])
            predictor_codes.append(batch.target_codes[index])
        generation_hidden = predictor_hidden
        predictor_hidden = torch.cat(predictor_hidden, dim=0)
        predictor_codes = torch.cat(predictor_codes, dim=0)
        predictor_logits, _ = self.talker.forward_sub_talker_finetune(
            predictor_codes, predictor_hidden
        )
        # The helper's generic causal-LM loss shifts labels, but these logits
        # have already been sliced into positions aligned with CB1-15.
        predictor_loss = aligned_predictor_cross_entropy(
            predictor_logits, predictor_codes[:, 1:]
        )
        with torch.no_grad():
            talker_predictions = logits.argmax(dim=-1)
            eos_id = self.talker.config.codec_eos_token_id
            valid = labels.ne(-100)
            cb0_mask = valid & labels.ne(eos_id)
            eos_mask = valid & labels.eq(eos_id)
            predictor_predictions = predictor_logits.argmax(dim=-1)
            predictor_correct = predictor_predictions.eq(predictor_codes[:, 1:])

            def masked_accuracy(correct, mask):
                count = mask.sum()
                if not int(count):
                    return torch.zeros((), device=correct.device)
                return correct.masked_select(mask).float().mean()

            talker_correct = talker_predictions.eq(labels)
            predictor_by_codebook = predictor_correct.float().mean(dim=0)
        gen_ctc_loss = talker_loss.new_zeros(())
        if gen_ctc_head is not None and texts is not None:
            gen_ctc_loss = generation_ctc_loss(
                gen_ctc_head, generation_hidden, texts
            )
        total_loss = (
            talker_loss
            + residual_weight * predictor_loss
            + gen_ctc_weight * gen_ctc_loss
        )
        return total_loss, {
            "talker_loss": talker_loss.detach(),
            "predictor_loss": predictor_loss.detach(),
            "gen_ctc_loss": gen_ctc_loss.detach(),
            "cb0_acc": masked_accuracy(talker_correct, cb0_mask).detach(),
            "eos_acc": masked_accuracy(talker_correct, eos_mask).detach(),
            "predictor_acc": predictor_correct.float().mean().detach(),
            "predictor_acc_by_codebook": predictor_by_codebook.detach(),
        }

    def _codec_suppress_ids(self):
        eos = int(self.talker.config.codec_eos_token_id)
        return [
            token
            for token in range(
                self.talker.config.vocab_size - 1024,
                self.talker.config.vocab_size,
            )
            if token != eos
        ]

    def sequence_log_probability(
        self,
        prompt_condition: torch.Tensor,
        source_condition: torch.Tensor,
        prompt_codes: torch.Tensor,
        target_codes: torch.Tensor,
        speaker_embedding: torch.Tensor,
        temperature: float = 0.8,
        top_k: int = 25,
        top_p: float = 0.95,
        residual_weight: float = 0.0,
    ):
        """Matched-sampling policy log π for Stage3 GRPO.

        residual_weight == 0 (CB0 line): sum CB0(+EOS) only; predictor is env.
        residual_weight  > 0 (pred line): CB0 stream-mean + weight * residual
        stream-mean, both under the same temp/top-k/top-p filters as rollout
        (including subtalker). Avoids v1's 16-codebook token-mean dilution.
        """
        need_residual = float(residual_weight) != 0.0
        embeddings, _, predictor_positions = self.build_one(
            prompt_condition,
            source_condition,
            prompt_codes,
            target_codes,
            speaker_embedding,
        )
        outputs = self.talker(
            inputs_embeds=embeddings[:-1].unsqueeze(0),
            attention_mask=torch.ones(
                1,
                embeddings.shape[0] - 1,
                dtype=torch.long,
                device=embeddings.device,
            ),
            output_hidden_states=need_residual,
            use_cache=False,
        )
        target_start = int(predictor_positions[0]) + 1
        talker_positions = torch.arange(
            target_start - 1,
            target_start + target_codes.shape[0],
            device=embeddings.device,
        )
        talker_targets = torch.cat(
            [
                target_codes[:, 0],
                torch.tensor(
                    [self.talker.config.codec_eos_token_id],
                    device=embeddings.device,
                ),
            ]
        )
        cb0_log_probs = sampling_log_probs(
            outputs.logits[0, talker_positions],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            suppress_ids=self._codec_suppress_ids(),
        )
        cb0_sum = cb0_log_probs.gather(1, talker_targets[:, None]).sum()
        if not need_residual:
            return cb0_sum

        # Same residual path as Stage2 CE: sub-talker / code-predictor heads.
        final_hidden = outputs.hidden_states[0][-1][0, predictor_positions]
        predictor_logits, _ = self.talker.forward_sub_talker_finetune(
            target_codes, final_hidden
        )
        residual_targets = target_codes[:, 1:]
        residual_log_probs = sampling_log_probs(
            predictor_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        residual_sum = residual_log_probs.gather(
            -1, residual_targets.unsqueeze(-1)
        ).sum()
        n_cb0 = max(int(talker_targets.numel()), 1)
        n_res = max(int(residual_targets.numel()), 1)
        return (cb0_sum / n_cb0) + float(residual_weight) * (residual_sum / n_res)
