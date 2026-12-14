"""Plan F2: joint 8-item supervised fine-tuning (LoRA + Muon) of Qwen3.8-27B on E-DAIC.

Differences to plan F1 (14_finetune_llm.py, kept unchanged for reproducibility):
    - the SAME prompt and JSON format as the zero-shot run (11_llm_score.py): all 8 items in one answer,
      so the `base` stage is a fair control for the zero-shot model;
    - loss on the expected item scores (+ their sum) instead of next-token cross-entropy only;
    - Muon optimiser, LoRA rank 16, 3 epochs.

Each training sample = (participant transcript, ALL 8 PHQ-8 items) -> '{"items": [i1, ..., i8]}'.
163 train sessions x 3 epochs, effective batch 8 (~62 optimizer steps).

Loss at the 8 digit positions:
    w_item  * SmoothL1(expected_items, true_items)
  + w_total * SmoothL1(expected_sum / 8, true_sum / 8)
  + w_ce    * CrossEntropy(full_vocab_logits, true_digit_token)

Prediction: single prefill on `prompt + '{"items": ['`, then 8 KV-cached steps reading the probabilities of
'0'..'3' at each item position (the argmax is fed back to condition the next item).

Stages (each writes $EDAIC_RUNS/llm_ft_<name>/<stage>/seed0/preds_<split>.csv for 04_evaluate.py):
    base   no training: same joint probability scoring with the original model -> dev + test (control)
    dev    train on TRAIN only, predict DEV                                     -> decision: dev CCC > 0.624 ?
           With --with-base (default for dev) the `base` control is run FIRST in the same job, on the
           model that is already loaded (one model load, one job instead of two).
    final  train on TRAIN + DEV, predict TEST (run only if `dev` passed)        -> test, evaluated once

    sbatch --export=ALL,CMD="python -u 18_finetune_llm_joint.py --config configs/ft_qwen_joint.yaml --stage dev" slurm/llm_job.sh
    sbatch --export=ALL,CMD="python -u 18_finetune_llm_joint.py --config configs/ft_qwen_joint.yaml --stage final" slurm/llm_job.sh
Quick pipeline test (4 sessions per split, 1 epoch, 2 steps): add --limit 4

Hang protection (a job must never sit silently on a GPU):
    - every step is logged immediately (flush), with the elapsed time;
    - start-up watchdog: if the model is not loaded after --startup-timeout minutes (default 20), the Python
      stack of every thread is written to the log and the job exits;
    - afterwards the stack is written to the log every --dump-every minutes (default 30) without exiting,
      so a later stall also shows where it is.
"""
import argparse
import faulthandler
import math
import os
import random
import re
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd

from edaic.config import load_config, save_config
from edaic.data import load_index
from edaic.metrics import ccc, report
from edaic.utils import save_df, save_json

_T0 = time.time()


def log(msg):
    """Timestamped, always flushed (Slurm log files are block-buffered otherwise)."""
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - _T0) / 60:5.1f} min] {msg}", flush=True)


score = import_module("11_llm_score")  # transcript_text(), ITEMS
ITEMS = score.ITEMS
ITEM_COLS = [f"item_{i}" for i in range(1, 9)]
BAR_DEV = 0.624  # dev CCC of zero-shot items + ridge (llm_part_ridge)

PREFIX = '{"items": ['
SEP = ", "
SUFFIX = "]}"

SYSTEM = (
    "You are an experienced clinical psychologist. You read the transcript of a semi-structured interview "
    "and estimate the participant's answers to the PHQ-8 depression questionnaire for the last two weeks. "
    "Each item is rated 0 = not at all, 1 = several days, 2 = more than half the days, 3 = nearly every day. "
    "Base every rating on what the participant says and how they say it; when an item is not discussed, "
    "give your best estimate from the overall impression of the interview. Answer with JSON only.")

USER = (
    "Interview transcript ({source}):\n\"\"\"\n{text}\n\"\"\"\n\n"
    "Rate the 8 PHQ-8 items:\n{items}\n\n"
    "Return exactly this JSON and nothing else:\n"
    "{{\"items\": [i1, i2, i3, i4, i5, i6, i7, i8]}}")


# ---------------------------------------------------------------- Muon optimizer
def _newton_schulz5(g, steps=5):
    """5-step Newton-Schulz orthogonalization (Keller Jordan / Moonlight)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


def make_muon_optimizer(params, lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.01):
    import torch

    class Muon(torch.optim.Optimizer):
        def __init__(self, params, lr, momentum, nesterov, ns_steps, weight_decay):
            defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                            ns_steps=ns_steps, weight_decay=weight_decay)
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            loss = closure() if closure is not None else None
            for group in self.param_groups:
                lr = group["lr"]
                mu = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                wd = group["weight_decay"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mu).add_(g)
                    u = g.add(buf, alpha=mu) if nesterov else buf
                    if p.ndim == 2:
                        u = _newton_schulz5(u, steps=ns_steps)
                        # Moonlight RMS-matched scaling: symmetric across tall/wide LoRA matrices (A & B)
                        u = u * (0.2 * math.sqrt(max(p.size(0), p.size(1))))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr)
            return loss

    return Muon(params, lr=lr, momentum=momentum, nesterov=nesterov,
                ns_steps=ns_steps, weight_decay=weight_decay)


# ---------------------------------------------------------------- data
def get_digit_ids(tok):
    ids = []
    for k in range(4):
        t = tok(str(k), add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"Expected single token for digit '{k}', got {t}")
        ids.append(t[0])
    return ids


def end_of_turn(tok):
    for t in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
        if tok.convert_tokens_to_ids(t) not in (None, tok.unk_token_id):
            return t
    return tok.eos_token or ""


def build_prompts(tok, cfg, rows):
    """One joint chat prompt per session (same system prompt and items as 11_llm_score.py)."""
    c = cfg["llm"]
    kw = dict(c.get("chat_template_kwargs", {}))
    items_txt = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(ITEMS))
    out = []
    for r in rows:
        text, src = score.transcript_text(r, cfg, c["text_source"], int(c.get("max_chars", 40000)))
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER.format(source=src, text=text, items=items_txt)}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append((int(r.id), p))
    return out


def encode_joint(tok, prompt, y_items, digit_ids, eot, max_len):
    """Build (input_ids, pred_positions, y_items) for one session.

    pred_positions[k] is the index whose logits predict item k's digit token.
    """
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    pref_ids = tok(PREFIX, add_special_tokens=False)["input_ids"]
    sep_ids = tok(SEP, add_special_tokens=False)["input_ids"]
    suf_ids = tok(SUFFIX + eot, add_special_tokens=False)["input_ids"]

    a_ids = list(pref_ids)
    rel_pos = []
    for k, val in enumerate(y_items):
        if k > 0:
            a_ids.extend(sep_ids)
        rel_pos.append(len(a_ids))
        a_ids.append(digit_ids[val])
    a_ids.extend(suf_ids)

    if len(p_ids) + len(a_ids) > max_len:  # cut the middle of the prompt (keeps instructions + tail)
        keep = max_len - len(a_ids)
        p_ids = p_ids[:keep // 2] + p_ids[-(keep - keep // 2):]

    pred_positions = [len(p_ids) + rel - 1 for rel in rel_pos]
    return p_ids + a_ids, pred_positions, list(y_items)


# ---------------------------------------------------------------- model
def load_base(c, f):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log(f"loading tokenizer from {c['model']}")
    tok = AutoTokenizer.from_pretrained(c["model"])
    log("loading model weights (BF16, device_map=auto)")
    kw = {"dtype": torch.bfloat16, "device_map": "auto"}
    if f.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(c["model"], **kw)
    except (ValueError, KeyError):  # vision-language checkpoint
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(c["model"], **kw)
    model.config.use_cache = False
    model.eval()
    log(f"model loaded on {next(model.parameters()).device}")
    return tok, model


def add_lora(model, f):
    import torch
    from peft import LoraConfig, get_peft_model
    if f.get("load_in_4bit"):
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    excl = [e.lower() for e in f.get("exclude_modules", [])]
    leaves = sorted({n.split(".")[-1] for n, m in model.named_modules()
                     if isinstance(m, torch.nn.Linear) and not any(e in n.lower() for e in excl)})
    leaves = [l for l in leaves if not any(e in l.lower() for e in excl)]
    excl_re = "|".join(map(re.escape, excl)) or "^$"
    target = rf"^(?!.*({excl_re})).*\.({'|'.join(map(re.escape, leaves))})$"
    log(f"LoRA on linear layers: {leaves}")
    lcfg = LoraConfig(r=int(f["lora_r"]), lora_alpha=int(f["lora_alpha"]), lora_dropout=float(f["lora_dropout"]),
                      target_modules=target, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    non_2d = sum(1 for p in model.parameters() if p.requires_grad and p.ndim != 2)
    log(f"trainable parameters: {n_tr / 1e6:.1f} M of {n_all / 1e9:.2f} B ({100 * n_tr / n_all:.2f} %, non-2D: {non_2d})")
    return model


_KEEP_OK = [None]  # does the model accept logits_to_keep=<index tensor>? (checked on the first call)


def logits_at(model, x, pos_t):
    """Logits only at the 8 digit positions: (8, V) float.

    The full logits tensor is seq_len x vocab (~250 k) -> several GB in the forward and backward pass;
    `logits_to_keep` with an index tensor computes the LM head only where it is needed.
    Falls back to the full logits if the model does not accept it.
    """
    if _KEEP_OK[0] is not False:
        try:
            lg = model(input_ids=x, logits_to_keep=pos_t).logits[0]
            if lg.shape[0] == len(pos_t):
                if _KEEP_OK[0] is None:
                    log("logits_to_keep: LM head computed at the 8 digit positions only")
                _KEEP_OK[0] = True
                return lg.float()
            _KEEP_OK[0] = False
            log("logits_to_keep ignored by the model -> full logits")
            return lg[pos_t].float()
        except TypeError:
            _KEEP_OK[0] = False
            log("logits_to_keep not supported -> full logits")
    return model(input_ids=x).logits[0, pos_t].float()


def train(model, tok, samples, digit_ids, f, out_dir):
    """Joint 8-item training with Muon + item/total SmoothL1 + light full-vocab CE."""
    import torch
    import torch.nn.functional as F

    rng = random.Random(int(f.get("seed", 0)))
    epochs = int(f.get("epochs", 3))
    accum = int(f.get("grad_accum", 8))
    n_steps = max(1, math.ceil(len(samples) * epochs / accum))
    warm = max(1, int(round(float(f.get("warmup_ratio", 0.08)) * n_steps)))
    base_lr = float(f["lr"])
    w_item = float(f.get("w_item", 1.0))
    w_total = float(f.get("w_total", 2.0))
    w_ce = float(f.get("w_ce", 0.15))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_muon_optimizer(
        params,
        lr=base_lr,
        momentum=float(f.get("muon_momentum", 0.95)),
        nesterov=bool(f.get("muon_nesterov", True)),
        ns_steps=int(f.get("muon_ns_steps", 5)),
        weight_decay=float(f.get("weight_decay", 0.01)),
    )
    lr_at = lambda s: base_lr * (
        min(1.0, (s + 1) / warm) if s < warm
        else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm)))
    )

    dev = next(model.parameters()).device
    digit_ids_t = torch.tensor(digit_ids, device=dev, dtype=torch.long)
    score_vals = torch.arange(4, device=dev, dtype=torch.float32)

    model.train()
    log(f"training (Muon): {len(samples)} sessions x {epochs} epoch(s), effective batch {accum}, {n_steps} steps, "
        f"lr {base_lr} (warm-up {warm}, cosine), loss weights item={w_item} total={w_total} ce={w_ce}")

    seq = []
    for _ in range(epochs):
        order = list(range(len(samples)))
        rng.shuffle(order)
        seq.extend(order)

    hist, step, t0 = [], 0, time.time()
    acc_loss, acc_tot_err, acc_mass = [], [], []
    for j, i in enumerate(seq):
        ids, pred_pos, y_items = samples[i]
        x = torch.tensor([ids], device=dev)
        pos_t = torch.tensor(pred_pos, device=dev, dtype=torch.long)
        pos_logits = logits_at(model, x, pos_t)                # (8, V)
        d_logits = pos_logits[:, digit_ids_t]                  # (8, 4)

        with torch.no_grad():
            mass = torch.softmax(pos_logits, dim=-1)[:, digit_ids_t].sum(dim=-1).min().item()
        probs = torch.softmax(d_logits, dim=-1)
        exp_items = (probs * score_vals).sum(dim=-1)          # (8,)

        y_f = torch.tensor(y_items, device=dev, dtype=torch.float32)
        y_tok = digit_ids_t[torch.tensor(y_items, device=dev, dtype=torch.long)]

        loss_item = F.smooth_l1_loss(exp_items, y_f, beta=0.5)
        loss_total = F.smooth_l1_loss(exp_items.sum() / 8.0, y_f.sum() / 8.0, beta=0.5)
        loss_ce = F.cross_entropy(pos_logits, y_tok)
        loss = w_item * loss_item + w_total * loss_total + w_ce * loss_ce

        (loss / accum).backward()
        acc_loss.append(loss.item())
        acc_tot_err.append(abs(exp_items.sum().item() - y_f.sum().item()))
        acc_mass.append(mass)

        last = j == len(seq) - 1
        if (j + 1) % accum == 0 or last:
            cur_lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            gn = torch.nn.utils.clip_grad_norm_(params, float(f.get("max_grad_norm", 1.0))).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            hist.append({
                "step": step + 1,
                "epoch": j // len(samples) + 1,
                "loss": float(np.mean(acc_loss)),
                "total_mae": float(np.mean(acc_tot_err)),
                "digit_mass_min": float(np.min(acc_mass)),
                "lr": cur_lr,
                "grad_norm": gn,
                "seconds": round(time.time() - t0, 1),
            })
            if (step + 1) % int(f.get("log_every", 1)) == 0 or last:
                h = hist[-1]
                log(f"step {h['step']:3d}/{n_steps} (ep {h['epoch']})  loss {h['loss']:.4f}  "
                    f"totMAE {h['total_mae']:.2f}  mass {h['digit_mass_min']:.3f}  lr {h['lr']:.2e}  "
                    f"gn {gn:.3f}  ({h['seconds']:.0f} s)")
            acc_loss, acc_tot_err, acc_mass = [], [], []
            step += 1

    save_df(os.path.join(out_dir, "train_log.csv"), pd.DataFrame(hist))
    model.eval()
    return hist


def predict(model, tok, prompts, digit_ids, max_len):
    """Autoregressive 8-item probability scoring with KV-cache (automatic fallback if cache unsupported)."""
    import torch
    dev = next(model.parameters()).device
    pref_ids = tok(PREFIX, add_special_tokens=False)["input_ids"]
    sep_ids = tok(SEP, add_special_tokens=False)["input_ids"]
    prev_cache_flag = getattr(model.config, "use_cache", False)
    model.config.use_cache = True
    use_kv = True

    rows = []
    with torch.inference_mode():
        for n, (pid, p) in enumerate(prompts, 1):
            p_ids = tok(p, add_special_tokens=False)["input_ids"]
            budget = max_len - len(pref_ids) - 32
            if len(p_ids) > budget:
                p_ids = p_ids[:budget // 2] + p_ids[-(budget - budget // 2):]
            cur_ids = p_ids + pref_ids
            past, step_ids = None, None

            for k in range(1, 9):
                if use_kv:
                    try:
                        if past is None:
                            out = model(input_ids=torch.tensor([cur_ids], device=dev), use_cache=True)
                        else:
                            attn = torch.ones((1, len(cur_ids)), dtype=torch.long, device=dev)
                            out = model(input_ids=torch.tensor([step_ids], device=dev), attention_mask=attn,
                                        past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        logits = out.logits[0, -1].float()
                    except Exception as e:
                        log(f"KV-cache step failed ({e}); falling back to uncached forward")
                        use_kv = False
                        past = None
                        out = model(input_ids=torch.tensor([cur_ids], device=dev), use_cache=False)
                        logits = out.logits[0, -1].float()
                else:
                    out = model(input_ids=torch.tensor([cur_ids], device=dev), use_cache=False)
                    logits = out.logits[0, -1].float()

                prob_all = torch.softmax(logits, -1)
                pr = prob_all[digit_ids]
                mass = pr.sum().item()
                pr = (pr / pr.sum().clamp_min(1e-12)).cpu().numpy()
                argm = int(pr.argmax())
                rows.append({
                    "id": pid, "item": k,
                    **{f"p{j}": float(pr[j]) for j in range(4)},
                    "expected": float((pr * np.arange(4)).sum()),
                    "argmax": argm,
                    "digit_mass": mass,
                })
                if k < 8:
                    step_ids = [digit_ids[argm]] + sep_ids
                    cur_ids = cur_ids + step_ids

            if n % 10 == 0 or n == len(prompts):
                log(f"  predicted {n}/{len(prompts)} sessions")

    model.config.use_cache = prev_cache_flag
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def evaluate(model, tok, cfg, idx, splits, digit_ids, max_len, out_dir, stage, limit):
    """Predict the given splits, write items_/preds_ files and print the metrics."""
    item_names = ["interest", "mood", "sleep", "energy", "appetite", "selfworth", "concentration", "psychomotor"]
    summary = {}
    for split in splits:
        rows = list(idx[idx.split == split].itertuples())
        log(f"[{stage}] predicting {split}: {len(rows)} sessions (joint 8-item)")
        pi = predict(model, tok, build_prompts(tok, cfg, rows), digit_ids, max_len)
        save_df(os.path.join(out_dir, f"items_{split}.csv"), pi)
        tot = pi.groupby("id").agg(pred=("expected", "sum"), pred_argmax=("argmax", "sum")).reset_index()
        df = idx[["id", "phq_score"]].merge(tot, on="id").rename(columns={"phq_score": "y"})
        save_df(os.path.join(out_dir, "seed0", f"preds_{split}.csv"), df[["id", "y", "pred", "pred_argmax"]])
        m = report(df.y, df.pred)
        m["ccc_argmax"] = float(ccc(df.y, df.pred_argmax))
        m["mean_pred"], m["mean_true"] = float(df.pred.mean()), float(df.y.mean())
        m["digit_mass_min"] = float(pi.digit_mass.min())
        if split != "test":
            wide = pi.pivot(index="id", columns="item", values="expected")
            lab_s = idx.set_index("id").loc[wide.index, ITEM_COLS]
            m["item_ccc"] = {item_names[k - 1]: float(ccc(lab_s[f"item_{k}"].values.astype(float), wide[k].values))
                             for k in range(1, 9) if lab_s[f"item_{k}"].notna().all()}
        summary[split] = m
        log(f"{stage} -> {split} (n={m['n']}): CCC {m['ccc']:.3f} (argmax {m['ccc_argmax']:.3f})  "
            f"RMSE {m['rmse']:.2f}  MAE {m['mae']:.2f}  mean pred {m['mean_pred']:.2f} vs true {m['mean_true']:.2f}  "
            f"min_mass {m['digit_mass_min']:.3f}")
        if "item_ccc" in m:
            log("   per-item CCC: " + "  ".join(f"{k}={v:+.2f}" for k, v in m["item_ccc"].items()))
        if split == "dev" and stage == "dev" and not limit:
            verdict = "PASSED -> run --stage final" if m["ccc"] > BAR_DEV else "NOT better -> stop fine-tuning"
            log(f"   bar (zero-shot items + ridge, dev): {BAR_DEV:.3f}  => {verdict}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ft_qwen_joint.yaml")
    ap.add_argument("--stage", required=True, choices=["base", "dev", "final"])
    ap.add_argument("--with-base", dest="with_base", action="store_true", default=None,
                    help="dev: run the base control first in the same job (default for dev)")
    ap.add_argument("--no-base", dest="with_base", action="store_false")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0, help="pipeline test: N sessions per split")
    ap.add_argument("--startup-timeout", type=float, default=20, help="minutes until the model must be loaded")
    ap.add_argument("--dump-every", type=float, default=30, help="minutes between stack dumps after start-up")
    a = ap.parse_args()

    faulthandler.enable(file=sys.stderr, all_threads=True)
    faulthandler.dump_traceback_later(a.startup_timeout * 60, exit=True, file=sys.stderr)
    log(f"start: stage={a.stage}, pid={os.getpid()}, host={os.uname().nodename}, "
        f"start-up watchdog {a.startup_timeout:.0f} min")

    cfg = load_config(a.config, a.set)
    c, f = cfg["llm"], cfg["ft"]
    random.seed(int(f.get("seed", 0)))
    np.random.seed(int(f.get("seed", 0)))
    log("importing torch")
    import torch
    torch.manual_seed(int(f.get("seed", 0)))
    log(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU'}")

    exp_dir = os.path.join(cfg["paths"]["runs"], f"llm_ft_{f['name']}")
    sfx = f"_limit{a.limit}" if a.limit else ""
    out_dir = os.path.join(exp_dir, a.stage + sfx)
    os.makedirs(out_dir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "config.yaml"))
    log(f"output -> {out_dir}")

    log(f"reading session index {cfg['paths']['index']}")
    idx = load_index(cfg["paths"]["index"])
    if not all(col in idx for col in ITEM_COLS):
        raise SystemExit("sessions.csv has no item_1..item_8 columns (Detailed_PHQ8_Labels.csv) - re-run 01_index.py")
    if a.limit:
        idx = idx.groupby("split").head(a.limit)
    labelled = idx[ITEM_COLS].notna().all(axis=1)
    train_splits = {"base": [], "dev": ["train"], "final": ["train", "dev"]}[a.stage]
    pred_splits = {"base": ["dev", "test"], "dev": ["dev"], "final": ["test"]}[a.stage]
    tr_rows = list(idx[idx.split.isin(train_splits) & labelled].itertuples())
    with_base = a.with_base if a.with_base is not None else (a.stage == "dev")
    log(f"{len(idx)} sessions; train on {train_splits or 'nothing'} ({len(tr_rows)}); predict {pred_splits}; "
        f"base control in this job: {with_base or a.stage == 'base'}")

    tok, model = load_base(c, f)
    digit_ids = get_digit_ids(tok)
    max_len = int(f.get("max_len", 8192))
    # start-up done: from now on dump the stacks regularly, without exiting
    faulthandler.cancel_dump_traceback_later()
    faulthandler.dump_traceback_later(a.dump_every * 60, repeat=True, exit=False, file=sys.stderr)

    summary = {"stage": a.stage, "trained_on": train_splits, "n_train_sessions": len(tr_rows)}
    if a.stage == "base" or (with_base and tr_rows):
        base_dir = os.path.join(exp_dir, "base" + sfx)
        os.makedirs(base_dir, exist_ok=True)
        save_config(cfg, os.path.join(base_dir, "config.yaml"))
        bsum = evaluate(model, tok, cfg, idx, ["dev", "test"], digit_ids, max_len, base_dir, "base", a.limit)
        save_json(os.path.join(base_dir, "metrics.json"), {"stage": "base", **bsum})
        if a.stage == "base":
            log(f"done -> {base_dir}")
            return

    if tr_rows:
        log("building training samples")
        eot = end_of_turn(tok)
        prompts = build_prompts(tok, cfg, tr_rows)
        lab = {int(r.id): [int(getattr(r, col)) for col in ITEM_COLS] for r in tr_rows}
        samples = [encode_joint(tok, p, lab[pid], digit_ids, eot, max_len) for pid, p in prompts]
        lens = np.array([len(s[0]) for s in samples])
        log(f"{len(tr_rows)} sessions ({'+'.join(train_splits)}); tokens/session: "
            f"median {np.median(lens):.0f}, max {lens.max()}")
        dist = np.bincount(np.array([v for l in lab.values() for v in l]), minlength=4)
        log(f"label distribution 0/1/2/3: {dist.tolist()}")
        if a.limit:
            f = {**f, "epochs": 1, "grad_accum": max(1, len(samples) // 2)}
        model = add_lora(model, f)
        train(model, tok, samples, digit_ids, f, out_dir)
        model.save_pretrained(os.path.join(out_dir, "adapter"))
        log(f"adapter saved -> {os.path.join(out_dir, 'adapter')}")

    summary.update(evaluate(model, tok, cfg, idx, pred_splits, digit_ids, max_len, out_dir, a.stage, a.limit))
    save_json(os.path.join(out_dir, "metrics.json"), summary)
    faulthandler.cancel_dump_traceback_later()
    log(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
