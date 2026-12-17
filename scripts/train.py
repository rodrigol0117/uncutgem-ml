"""Train GemNet on simulated Uncut Gem measurements. EVERYTHING HERE IS SIMULATED.

python scripts/train.py --n-train 400000 --epochs 12 --out uncutgem_ml/weights/gemnet.pt

Half of the training examples come with the unit's calibration run, half
without, so one model works either way. 10% of units have no quantum signal,
so the model learns to say "no signal".
"""
import argparse, json, sys, time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from uncutgem_ml.sim import SimConfig, simulate  # noqa: E402
from uncutgem_ml.model import GemNet, make_inputs, save  # noqa: E402

TRAIN_CFG = replace(SimConfig(), p_no_signal=0.15)
CHUNK = 5000


def _sim(seed):
    d = simulate(CHUNK, TRAIN_CFG, seed=seed, calibration=True)
    rng = np.random.default_rng(seed + 7)
    use_cal = rng.uniform(size=CHUNK) < 0.5
    X = make_inputs(d["led_on"], d["led_off"], d["cal_on"] - d["cal_off"])
    X[~use_cal, 4:] = 0.0
    return (X, d["B_mT"], d["clean_odmr"], d["has_signal"], d["interference_mask"])


def dataset(n, seed0, workers=4):
    with Pool(workers) as p:
        parts = p.map(_sim, range(seed0, seed0 + n // CHUNK))
    return [torch.from_numpy(np.concatenate([p[i] for p in parts])) for i in range(5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=400000)
    ap.add_argument("--n-val", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "uncutgem_ml" / "weights" / "gemnet.pt"))
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    t0 = time.time()
    # training seeds start at 10_000, validation at 900_000; test sets use < 1000
    Xtr, ytr, Str, Htr, Mtr = dataset(a.n_train, 10_000 + a.seed * 1000)
    Xva, yva, Sva, Hva, Mva = dataset(a.n_val, 900_000)
    print(f"simulated {len(Xtr)} train / {len(Xva)} val in {time.time()-t0:.0f}s", flush=True)

    model = GemNet()
    print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(Xtr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss()
    # "no signal" units are rarer, so weight them up (balanced classes)
    sig_w = float((1 - TRAIN_CFG.p_no_signal) / TRAIN_CFG.p_no_signal)

    def sig_loss(logit, has):
        w = torch.where(has > 0.5, torch.ones_like(has), torch.full_like(has, sig_w))
        return (w * nn.functional.binary_cross_entropy_with_logits(logit, has, reduction="none")).sum() / w.sum()
    log, best, start = [], 1e9, 0
    state = Path(a.out).with_suffix(".resume.pt")
    if state.exists():   # pick up where a restarted run stopped
        st = torch.load(state, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        log, best, start = st["log"], st["best"], st["epoch"] + 1
        torch.set_rng_state(st["rng"])
        print("resumed after epoch", st["epoch"], flush=True)
    for ep in range(start, a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tl = 0.0
        nb = len(Xtr) // a.batch
        for i in range(nb):
            idx = perm[i * a.batch:(i + 1) * a.batch]
            o = model(Xtr[idx])
            has = Htr[idx]
            if ep == 0:   # learn the mean first, then the error bar
                lb = (has * (o["mu"] - ytr[idx]) ** 2).sum() / has.sum().clamp(min=1)
            else:
                nll = o["log_sigma"] + 0.5 * ((o["mu"] - ytr[idx]) / o["log_sigma"].exp()) ** 2
                lb = (has * nll).sum() / has.sum().clamp(min=1)
            loss = (lb + 2.0 * ((o["spec"] - Str[idx]) ** 2).mean()
                    + 0.3 * sig_loss(o["signal_logit"], has) + 0.3 * bce(o["mask_logit"], Mtr[idx]))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item()
            if i % 200 == 0:
                print(f"  epoch {ep} step {i}/{nb} loss {loss.item():.3f} {(time.time()-t0)/60:.1f} min", flush=True)
        model.eval()
        with torch.no_grad():
            outs = [model(Xva[j:j + 2048]) for j in range(0, len(Xva), 2048)]
        cat = lambda k: torch.cat([o[k] for o in outs])
        mu, sg = cat("mu"), cat("log_sigma").exp()
        h = Hva > 0.5
        err = (mu - yva).abs()[h]
        cal = Xva[:, 5, 0] > 0.5
        rec = dict(epoch=ep, train_loss=tl / nb,
                   val_median_abs_err=float(err.median()),
                   val_median_abs_err_with_cal=float((mu - yva).abs()[h & cal].median()),
                   val_median_abs_err_no_cal=float((mu - yva).abs()[h & ~cal].median()),
                   val_cover_1sigma=float((err < sg[h]).float().mean()),
                   val_signal_acc=float(((cat("signal_logit") > 0).float() == Hva).float().mean()),
                   val_no_signal_detected=float((cat("signal_logit")[Hva < 0.5] < 0).float().mean()),
                   val_mask_acc=float(((cat("mask_logit") > 0).float() == Mva).float().mean()),
                   minutes=(time.time() - t0) / 60)
        log.append(rec); print(json.dumps(rec), flush=True)
        score = rec["val_median_abs_err"]
        if ep > 0 and score < best:
            best = score
            save(model, a.out, meta=dict(trained_on="SIMULATED data only", epochs=ep + 1,
                                         n_train=len(Xtr), val=rec))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        log=log, best=best, epoch=ep, rng=torch.get_rng_state()), state)
    Path(a.out).with_suffix(".log.json").write_text(json.dumps(log, indent=1))
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
