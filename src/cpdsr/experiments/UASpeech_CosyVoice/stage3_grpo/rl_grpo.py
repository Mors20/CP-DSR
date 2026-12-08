"""Train the CosyVoice prefix policy with group-relative sequence rewards."""

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings, resolve_arguments as _cpdsr_argument_resolver
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)

import argparse, json, os, random, time
import numpy as np
import torch
import torch.distributed as dist
import common as C
import path_config as P
from cosy_core import load_cosy_components
from train_prefix import encode_feats_ctc_probs, compress_batch
from infer_full import build_from_ckpt
from rl_reward import ContentReward


def top_k_top_p_filter(logits, top_k=0, top_p=1.0):
    """logits [B,V] -> filtered logits (–inf on removed) for sampling only."""
    B, V = logits.shape
    out = logits.clone()
    if top_k and top_k < V:
        kth = out.topk(top_k, dim=-1).values[:, -1, None]
        out[out < kth] = float("-inf")
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(out, descending=True, dim=-1)
        probs = sorted_logits.softmax(-1).cumsum(-1)
        remove = probs > top_p
        remove[:, 1:] = remove[:, :-1].clone(); remove[:, 0] = False
        for b in range(B):
            out[b, sorted_idx[b, remove[b]]] = float("-inf")
    return out


@torch.no_grad()
def rollout(model, prefix_embed, n, dev, temp, top_k, top_p, max_speech, min_speech):
    """Sample n speech-token candidates from [prefix][TASK]... . Returns list of id-lists."""
    pf = prefix_embed.expand(n, -1, -1).contiguous()          # [n,P,896]
    Pf = pf.shape[1]
    task = model.special_embedding.weight[1].reshape(1, 1, -1).expand(n, 1, -1)
    emb = torch.cat([pf, task], dim=1)
    stop = set(int(x) for x in model.stop_token_ids)
    V = model.speech_token_size
    seqs = [[] for _ in range(n)]
    done = [False] * n
    for t in range(max_speech):
        hidden = model.forward_hidden(emb, [Pf] * n, [emb.shape[1]] * n, mem=None, mem_valid=None)
        logits = model.speech_head(hidden[:, -1]).float()      # [n,V(+specials)]
        filt = top_k_top_p_filter(logits / max(temp, 1e-6), top_k, top_p)
        probs = filt.softmax(-1)
        nxt = torch.multinomial(probs, 1).squeeze(1)           # [n]
        for i in range(n):
            if done[i]:
                continue
            tk = int(nxt[i])
            if (tk in stop or tk >= V) and len(seqs[i]) >= min_speech:
                done[i] = True
            elif tk < V:
                seqs[i].append(tk)
        if all(done):
            break
        emb = torch.cat([emb, model.speech_embedding(nxt.clamp(max=V - 1)).unsqueeze(1)], dim=1)
    return seqs


def seq_logp(model, prefix_embed, ids, dev):
    """log π(ids | prefix) under CURRENT params (teacher-forced, one pass, WITH grad)."""
    pf = prefix_embed                                          # [1,P,896]
    Pf = pf.shape[1]
    task = model.special_embedding.weight[1].reshape(1, 1, -1)
    tok = torch.tensor([ids], device=dev)
    sp = model.speech_embedding(tok)                           # [1,L,896]
    emb = torch.cat([pf, task, sp[:, :-1]], dim=1)             # predicts ids[0..L-1] at pos Pf..Pf+L-1
    N = emb.shape[1]
    hidden = model.forward_hidden(emb, [Pf], [N], mem=None, mem_valid=None)
    logits = model.speech_head(hidden[:, Pf:Pf + len(ids)]).float()
    logp = logits.log_softmax(-1)
    return logp[0, torch.arange(len(ids), device=dev), tok[0]].sum()



def ddp_sync_grads(params, world, bucket_cap_numel=25_000_000):
    """Coalesce gradient all-reduce into large buckets to avoid per-parameter NCCL overhead."""
    bucket = []
    n = 0
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p, memory_format=torch.preserve_format)
        bucket.append(p.grad)
        n += p.grad.numel()
        if n >= bucket_cap_numel:
            dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
            for g in bucket:
                g.div_(world)
            bucket = []
            n = 0
    if bucket:
        dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
        for g in bucket:
            g.div_(world)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", required=True)             # SFT policy = init & (frozen) ref
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=os.path.join(P.DATA_ROOT, "piper_tgt", "pairs_train_os_filt04.jsonl"))
    ap.add_argument("--cosy_root", default=_cpdsr_path('CosyVoice'))
    ap.add_argument("--cosy_model", default=os.path.join(P.DATA_ROOT, "pretrained_models", "CosyVoice2-0.5B"))
    ap.add_argument("--n", type=int, default=4)               # official rollout n
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-6)         # official
    ap.add_argument("--utts_per_step", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--max_speech", type=int, default=200)
    ap.add_argument("--min_ref_words", type=int, default=0)
    ap.add_argument("--max_ref_words", type=int, default=0)   # 0 = no cap; small (e.g. 6) = fast/word-focused
    ap.add_argument("--adv_eps", type=float, default=1e-4)
    ap.add_argument("--reward_asr", default="small", help="whisper size for reward (small=fast); eval stays medium/large")
    ap.add_argument("--w2v_ckpt", default="", help="override frontend dir for unfrozen-fronted checkpoints")
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world > 1
    if ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        dev = f"cuda:{local_rank}"
    else:
        dev = "cuda"
    is_main = rank == 0
    if is_main:
        os.makedirs(args.out, exist_ok=True)
    if ddp:
        dist.barrier()

    cosy_lm, _ = load_cosy_components(args.cosy_model, args.cosy_root, dev)
    ck = _cpdsr_checkpoint_load(args.init_ckpt, map_location="cpu")
    built = build_from_ckpt(cosy_lm, ck, dev, args.w2v_ckpt)
    (model, audio_enc, frontend, blank, id2char, compress, *_rest) = built
    alpha_head = _rest[-1] if _rest else None
    model.train(); audio_enc.eval()                            # policy = LoRA; prefix extractor frozen
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
    print(f"[rank {rank}/{world}] [params] trainable(LoRA) = {sum(p.numel() for p in lora_params)/1e6:.3f}M", flush=True)
    opt = torch.optim.AdamW(lora_params, lr=args.lr)
    start_step = 0
    last_path = os.path.join(args.out, "last.pt")
    if os.path.exists(last_path):
        rck = _cpdsr_checkpoint_load(last_path, map_location="cpu")
        if "model" in rck:
            model.load_trainable_state_dict(rck["model"])
        if "audio_enc" in rck:
            audio_enc.load_state_dict(rck["audio_enc"])
        if "opt" in rck:
            try:
                opt.load_state_dict(rck["opt"])
                print(f"[resume] optimizer loaded from {last_path}", flush=True)
            except Exception as _e:
                print(f"[resume] opt load skipped: {type(_e).__name__} {_e}", flush=True)
        start_step = int(rck.get("step", 0))
        print(f"[resume] {last_path} step={start_step}", flush=True)
    reward = ContentReward(args.cosy_model, args.cosy_root, dev, asr=args.reward_asr)

    rows = []
    for l in open(args.manifest, encoding="utf-8"):
        d = _cpdsr_json_loads(l)
        t = d.get("text_norm") or d.get("text") or ""
        w = len(t.split())
        if args.min_ref_words and w < args.min_ref_words:
            continue
        if args.max_ref_words and w > args.max_ref_words:
            continue
        if d.get("src") and d.get("tgt") and t:
            rows.append({"src": d["src"], "tgt": d["tgt"], "text": t})
    print(f"[rank {rank}/{world}] [data] {len(rows)} utts (word range [{args.min_ref_words},{args.max_ref_words or 'inf'}])", flush=True)
    if args.smoke:
        args.steps, args.utts_per_step, args.n = 2, 2, 2

    def prefix_of(src):
        audio = C.load_resample(src, 16000).astype(np.float32)
        with torch.no_grad():
            feat, ctc_arg, nvalids, pblank = encode_feats_ctc_probs(frontend, [audio], dev)
            if alpha_head is not None:
                pblank = 1.0 - alpha_head.compute(feat, frontend)
            comp = compress_batch(feat, ctc_arg, nvalids, blank, compress, pblank=pblank)
            pf, _ = audio_enc.encode_list(comp, dev)
        return pf[0].unsqueeze(0)                              # [1,P,896]

    roll = {"reward": 0.0, "best": 0.0, "adv_abs": 0.0, "nnz": 0}
    t0 = time.time(); step = start_step
    while not args.steps or step < args.steps:
        rng = random.Random(0 + rank * 1000003 + step * 9176)
        batch = [rows[rng.randrange(len(rows))] for _ in range(args.utts_per_step)]
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0; nseen = 0; step_r = []; step_best = []
        for utt in batch:
            pf = prefix_of(utt["src"])
            min_sp = 1
            cands = rollout(model, pf, args.n, dev, args.temp, args.top_k, args.top_p, args.max_speech, min_sp)
            scored = reward.score_group(cands, utt["tgt"], utt["text"])
            rs = np.array([s[0] for s in scored], dtype=np.float32)
            step_r.append(rs.mean()); step_best.append(rs.max())
            if rs.std() < 1e-6:                                # no signal in this group -> skip
                continue
            adv = (rs - rs.mean()) / (rs.std() + args.adv_eps)
            for ids, a in zip(cands, adv):
                if not ids:
                    continue
                lp = seq_logp(model, pf, ids, dev)
                (-(float(a) * lp) / (args.utts_per_step * args.n)).backward()
                step_loss += float(a) * float(lp.detach()); nseen += 1
                roll["adv_abs"] += abs(float(a)); roll["nnz"] += 1
        _global_nseen = torch.tensor([nseen], device=dev, dtype=torch.int32)
        if ddp:
            dist.all_reduce(_global_nseen, op=dist.ReduceOp.SUM)
        if int(_global_nseen.item()) > 0:
            if ddp:
                ddp_sync_grads(lora_params, world)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
        step += 1
        roll["reward"] += float(np.mean(step_r)); roll["best"] += float(np.mean(step_best))
        if step % args.log_every == 0:
            d = args.log_every
            if is_main:
                print(f"step {step} reward {roll['reward']/d:.3f} best_of_{args.n} {roll['best']/d:.3f} "
                      f"|adv| {roll['adv_abs']/max(roll['nnz'],1):.2f} upd/step {roll['nnz']/d:.1f} "
                      f"{d/(time.time()-t0):.2f}it/s world {world}", flush=True)
            roll = {"reward": 0.0, "best": 0.0, "adv_abs": 0.0, "nnz": 0}; t0 = time.time()
        if args.save_every and step % args.save_every == 0:
            if is_main:
                sd = {"step": step, "args": ck["args"], "model": model.trainable_state_dict(),
                      "audio_enc": audio_enc.state_dict(), "opt": opt.state_dict()}
                for k in ("mem_proj", "aux_ctc_head", "gen_ctc_head", "seg_fusion", "alpha_head", "frontend_trainable"):
                    if k in ck:
                        sd[k] = ck[k]
                torch.save(sd, last_path)
                torch.save({k: v for k, v in sd.items() if k != "opt"}, os.path.join(args.out, f"step_{step}.pt"))
                print(f"[save] step_{step}.pt", flush=True)
            if ddp:
                dist.barrier()
    print("[done]", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
