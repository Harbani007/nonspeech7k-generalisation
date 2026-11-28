"""Fine-tune a speech-pretrained encoder (Whisper-small encoder or WavLM Base+) on Nonspeech7k.

Pre-registered: docs/PREREGISTRATION_SPEECH_MODELS.md. Same protocol as the AST runs of ast_finetune.py (4 epochs x 768
samples, batch 32, AdamW, OneCycle, model selection on validation macro-F1, test scored once, same lock / checkpoint /
resume logic, same output files), so dl_report.py, error_clustering.py and the source-clustering diagnostic work unchanged.

Input: the 16 kHz 4 s waveform cache of `ast_finetune.py waves` (waves.f16 + clips.csv). Model: ssl_models.SSLClassifier
(encoder + mean pooling + new linear head). Whisper: clip padded to 30 s, only the first 200 of 1500 encoder frames pooled.

  python ssl_finetune.py train --arch whisper --data /workspace/splits --cache /workspace/work/waves_pc200_edgefix \
      --seed 0 --amp --out runs/whisper_ft_source_disjoint_standard_s0
  (waves.f16 are float16 16 kHz waveforms; clips.csv selects the same clips as every AST run.)

Debug only: SSL_HALT_AFTER_EPOCH=n stops right after epoch n's checkpoint (used by the resume smoke test).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ast_finetune import acquire_lock, atomic_save, batch_pair_stats
from dl_data import CLASSES
from dl_metrics import metrics
from ssl_models import HF_NAMES, SSLClassifier, build_encoder, layer_index
from train_cnn import sample_weights

GRAD_SUFFIXES = ("q_proj.weight", "out_proj.weight", "fc1.weight", "fc2.weight",
                 "intermediate_dense.weight", "output_dense.weight")


def ssl_name(n):
    """'layers.11.fc1.weight' -> 'ssl_layer_11.fc1.weight' (also for WavLM's 'encoder.layers.11....')."""
    i = layer_index(n)
    return n if i is None else f"ssl_layer_{i}." + n.split(f"layers.{i}.", 1)[1]


def cmd_train(a):
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "test_metrics.json")):
        raise SystemExit(f"{a.out} already has test_metrics.json; refusing to overwrite a finished run")
    lock = acquire_lock(a.out)
    try:
        _train(a, lock)
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def _train(a, lock):
    torch.manual_seed(a.seed)
    sp = pd.read_csv(os.path.join(a.data, "splits.csv"))
    clips = pd.read_csv(os.path.join(a.cache, "clips.csv"))
    H = np.load(os.path.join(a.cache, "waves.f16"), mmap_mode="r")
    assert int(open(os.path.join(a.cache, "waves.f16.done")).read()) == len(clips), "waves.f16 incomplete"
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    use_amp = a.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"device {dev}; mixed precision {use_amp}; arch {a.arch} ({a.hf_name}); torch {torch.__version__}", flush=True)
    info = sp.iloc[clips.row.values].reset_index(drop=True)
    pos = {p: np.where(clips.part.values == p)[0] for p in ("train", "val", "test")}
    y = torch.tensor(info.y.values, dtype=torch.long)

    enc, fe, norm = build_encoder(a.arch, a.hf_name, pretrained=not a.tiny, tiny=a.tiny)
    torch.manual_seed(a.seed)  # same new-head initialisation for every arch-independent seed, as in the AST runs
    model = SSLClassifier(a.arch, enc, fe, norm, a.top_n, len(CLASSES), a.hf_name)
    a.top_n, a.freeze_k = model.top_n, model.freeze_k  # resolved values (top_n 0 = all layers)  # same field name as the AST runs (number of frozen lower layers)
    model.to(dev)
    encp = [p for _, p in model.encoder_named_trainable()]
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters()) - n_tr
    opt = torch.optim.AdamW([{"params": encp, "lr": a.lr}, {"params": list(model.head.parameters()), "lr": a.head_lr}],
                            weight_decay=a.wd)
    steps_per_epoch = a.samples_per_epoch // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.head_lr], total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.1)
    dtr = info.iloc[pos["train"]].reset_index(drop=True)
    w = sample_weights(dtr, a.sampler)
    gid = torch.tensor(pd.factorize(info.group.values)[0], dtype=torch.long)
    gen = torch.Generator().manual_seed(1000 + a.seed)
    w_before = {n: p.detach().clone() for n, p in model.encoder_named_trainable()}

    # ---- resume -----------------------------------------------------------------------------------------------
    run_args = {k: v for k, v in vars(a).items() if k not in ("out", "device", "amp")}
    hist, best, seen, grad_log, step_log, start_ep = [], -1.0, [], [], [], 1
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        st = torch.load(last, weights_only=False, map_location=dev)
        if st["args"] != run_args:
            raise SystemExit(f"{last} was written with different arguments; refusing to resume:\n{st['args']}\n{run_args}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"].cpu()); torch.set_rng_state(st["torch_rng"].cpu())
        if "scaler" in st:
            scaler.load_state_dict(st["scaler"])
        hist, best, seen, grad_log, step_log = st["hist"], st["best"], st["seen"], st["grad_log"], st["step_log"]
        start_ep = st["epoch"] + 1
        print(f"resuming after epoch {st['epoch']} from {last}", flush=True)
    print(f"{a.arch}: trainable params {n_tr:,}; frozen params {n_frozen:,}; top_n {a.top_n} (freeze_k {a.freeze_k}); "
          f"train pool {len(dtr)} clips / {dtr.group.nunique()} sources; val {len(pos['val'])}; test {len(pos['test'])}; "
          f"sampler {a.sampler}", flush=True)

    def batch_waves(ix):
        return torch.from_numpy(np.asarray(H[ix], np.float32)).to(dev)

    @torch.no_grad()
    def predict(ix, return_emb=False):
        model.eval()
        embs = []
        for i in range(0, len(ix), a.eval_batch):
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                embs.append(model.pooled(batch_waves(ix[i:i + a.eval_batch])).float())
        embs = torch.cat(embs)
        p = F.softmax(model.head(embs), 1).cpu().numpy()
        return (p, embs.cpu().numpy()) if return_emb else p

    def gnorm(params):
        g = [p.grad for p in params if p.grad is not None]
        return float(torch.sqrt(sum((x.float() ** 2).sum() for x in g))) if g else 0.0

    t0 = time.time()
    halt = int(os.environ.get("SSL_HALT_AFTER_EPOCH", 0))
    for ep in range(start_ep, a.epochs + 1):
        model.train()
        draw = torch.multinomial(w, steps_per_epoch * a.batch, replacement=True, generator=gen).numpy()
        seen.append(draw)
        tot = ce_tot = 0.0
        ep_steps = []
        for s in range(steps_per_epoch):
            b = draw[s * a.batch:(s + 1) * a.batch]
            ix = pos["train"][b]
            ib = ix[np.argsort(ix)]  # memmap reads want sorted indices
            yb, gb = y[ib].to(dev), gid[ib].to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch_waves(ib))
            ce = F.cross_entropy(logits.float(), yb)
            n_pairs, frac = batch_pair_stats(yb, gb)
            rec = dict(epoch=ep, step=s, bgswap_frac=0.0, ce=ce.item(), supcon=np.nan, loss=ce.item(),
                       cross_source_pairs=n_pairs, anchors_with_positive=frac)
            opt.zero_grad()
            scaler.scale(ce).backward()
            scaler.unscale_(opt)
            rec["enc_grad_norm"] = gnorm(encp)
            rec["head_grad_norm"] = gnorm(model.head.parameters())
            rec["proj_grad_norm"] = 0.0
            if s == 0:
                grad_log.append(dict(epoch=ep, **{ssl_name(n): float(q.grad.norm()) for n, q in model.encoder_named_trainable()
                                                  if q.grad is not None and n.endswith(GRAD_SUFFIXES)}))
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += ce.item(); ce_tot += ce.item()
            ep_steps.append(rec)
            os.utime(lock)
            if s % 8 == 0:
                print(f"  ep {ep} step {s}/{steps_per_epoch} ce {ce.item():.3f} enc_grad {rec['enc_grad_norm']:.3e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        step_log.extend(ep_steps)
        E = pd.DataFrame(ep_steps)
        pv = predict(pos["val"])
        yv = y[pos["val"]].numpy()
        vloss = float(F.nll_loss(torch.log(torch.from_numpy(pv) + 1e-9), torch.from_numpy(yv)))
        m = metrics(yv, pv.argmax(1), len(CLASSES))
        hist.append(dict(epoch=ep, train_loss=tot / steps_per_epoch, train_ce=ce_tot / steps_per_epoch,
                         train_supcon=0.0, train_adv=0.0, adv_recording_acc=0.0,
                         anchors_with_positive=E.anchors_with_positive.mean(),
                         cross_source_pairs_per_batch=E.cross_source_pairs.mean(), enc_grad_norm=E.enc_grad_norm.mean(),
                         val_loss=vloss, val_acc=m["accuracy"], val_macro_f1=m["macro_f1"],
                         val_bal_acc=m["balanced_accuracy"], elapsed_s=time.time() - t0))
        print(f"epoch {ep} train_loss {tot / steps_per_epoch:.3f} val_loss {vloss:.3f} val_acc {m['accuracy']:.3f} "
              f"val_macroF1 {m['macro_f1']:.3f} ({time.time() - t0:.0f}s)"
              + (f" peak_gpu {torch.cuda.max_memory_allocated() / 1e9:.1f}GB" if dev.type == "cuda" else ""), flush=True)
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            pd.DataFrame(pv, columns=[f"p_{c}" for c in CLASSES]).assign(y=yv).to_csv(os.path.join(a.out, "val_predictions.csv"), index=False)
            atomic_save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, arch=a.arch,
                             hf_name=a.hf_name, top_n=a.top_n, freeze_k=a.freeze_k, mode="finetune", classes=CLASSES,
                             tiny=a.tiny, epoch=ep, args=vars(a)), os.path.join(a.out, "best.pt"))
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=gen.get_state(),
                         torch_rng=torch.get_rng_state(), scaler=scaler.state_dict(), hist=hist, best=best, seen=seen,
                         grad_log=grad_log, step_log=step_log, epoch=ep, args=run_args), last)
        if halt and ep == halt:
            raise SystemExit(f"SSL_HALT_AFTER_EPOCH={halt}: stopping after epoch {ep} (debug)")
    pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)
    pd.DataFrame(step_log).to_csv(os.path.join(a.out, "step_log.csv"), index=False)
    if grad_log:
        pd.DataFrame(grad_log).to_csv(os.path.join(a.out, "grad_norms.csv"), index=False)

    # how far did the pretrained weights move? (final weights vs the pretrained checkpoint)
    drift = {n: float((p.detach() - w_before[n]).norm() / w_before[n].norm()) for n, p in model.encoder_named_trainable()
             if w_before[n].norm() > 0}  # zero-norm tensors (e.g. zero-initialised biases) have no defined relative change
    ck = torch.load(os.path.join(a.out, "best.pt"), weights_only=False, map_location=dev)
    model.load_state_dict(ck["state_dict"])
    pt, et = predict(pos["test"], return_emb=True)
    np.save(os.path.join(a.out, "test_embeddings.npy"), et.astype(np.float16))
    res = metrics(y[pos["test"]].numpy(), pt.argmax(1), len(CLASSES))
    res.update(device=str(dev), mixed_precision=use_amp, inputs="wave",
               peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0)
    seen = np.concatenate(seen)
    res.update(dict(best_epoch=ck["epoch"], best_val_macro_f1=best, trainable_params=n_tr, train_seconds=time.time() - t0,
                    max_relative_weight_change=max(drift.values()) if drift else 0.0,
                    mean_relative_weight_change=float(np.mean(list(drift.values()))) if drift else 0.0,
                    distinct_sources_seen=int(dtr.group.iloc[np.unique(seen)].nunique()), **vars(a)))
    pd.Series(drift).rename("relative_change").to_csv(os.path.join(a.out, "weight_drift.csv"))
    p = info.iloc[pos["test"]][["filename", "y", "cls", "group", "source"]].reset_index(drop=True)
    p["pred"] = pt.argmax(1)
    for i, c in enumerate(CLASSES):
        p[f"p_{c}"] = pt[:, i]
    p.to_csv(os.path.join(a.out, "test_predictions.csv"), index=False)
    # test_metrics.json is written last: its presence marks a complete run
    json.dump(res, open(os.path.join(a.out, "test_metrics.json.tmp"), "w"), indent=1)
    os.replace(os.path.join(a.out, "test_metrics.json.tmp"), os.path.join(a.out, "test_metrics.json"))
    if os.path.exists(last):  # finished: the resume checkpoint (optimizer state, large) is no longer needed
        os.remove(last)
    print(f"TEST: acc {res['accuracy']:.3f} macroF1 {res['macro_f1']:.3f} bal_acc {res['balanced_accuracy']:.3f}; "
          f"max relative change of pretrained weights {res['max_relative_weight_change']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arch", choices=["whisper", "wavlm"], required=True)
    t.add_argument("--hf-name", default=None, help="Hugging Face checkpoint (default: whisper-small / wavlm-base-plus)")
    t.add_argument("--data", required=True, help="dir with splits.csv")
    t.add_argument("--cache", required=True, help="waves dir of `ast_finetune.py waves --edge-hold` (waves.f16, clips.csv)")
    t.add_argument("--top-n", type=int, default=0, help="fine-tune the top N transformer layers (0 = all: 12 for whisper-small and WavLM Base+)")
    t.add_argument("--sampler", choices=["standard", "source"], default="standard")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--samples-per-epoch", type=int, default=768)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--eval-batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--head-lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-2)
    t.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    t.add_argument("--amp", action="store_true", help="fp16 mixed precision on CUDA")
    t.add_argument("--tiny", action="store_true", help="plumbing test only: small random-init encoder, no download")
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    a.hf_name = a.hf_name or HF_NAMES[a.arch]
    cmd_train(a)


if __name__ == "__main__":
    main()
