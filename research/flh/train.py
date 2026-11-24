"""058 harness training: an architecture's own `create_model` module, trained by an explicit loop whose defaults are the
production NNNC loop (recipe.PRODUCTION) and whose knobs are the recipe's fields. Seeds `random`, `np.random` and
`mx.random` from the cell seed right before model construction and draws every epoch's permutation from a seeded
generator, so a cell is reproducible regardless of import order (research R9)."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

MEM_BUDGET_GB = 40.0


class MemoryRefused(RuntimeError):
    """the memory pre-flight refused the cell (CLI exit 6)"""


def _mx():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    return mx, nn, optim


def build_model(arch: str, size: str, W: int, F: int, seed: int):
    from research.flh.inputs import _paths
    from research.flh.registry import sized_class

    _paths()
    mx, _, _ = _mx()
    random.seed(seed)
    np.random.seed(seed)
    mx.random.seed(seed)
    cls = sized_class(arch, size)
    clf = cls("flh", W, F, tag="")
    clf.num_classes = 3
    model = clf.create_model(W, F)
    if model is None:
        raise RuntimeError(f"{arch}: create_model returned None")
    return model


def _probs(model, fd, role: str, bs: int = 8192) -> np.ndarray:
    mx, _, _ = _mx()
    pi, t = fd.windows(role)
    model.eval()
    out = []
    for i in range(0, len(t), bs):
        p = model(mx.array(fd.batch(pi[i:i + bs], t[i:i + bs])))
        mx.eval(p)
        out.append(np.array(p, dtype=np.float64))
    return np.concatenate(out) if out else np.zeros((0, 3))


def _focal_np(y: np.ndarray, p: np.ndarray, alpha, gamma) -> float:
    oh = np.eye(3)[y]
    p = np.clip(p, 1e-7, 1 - 1e-7)
    pt = oh * p + (1 - oh) * (1 - p)
    ce = -oh * np.log(p)
    return float(10 * np.mean(np.sum((1 - pt) ** gamma * oh * np.asarray(alpha) * ce, axis=1)))   # = the MLX focal loss


def _metrics(y: np.ndarray, p: np.ndarray, alpha, gamma) -> dict:
    from sklearn.metrics import matthews_corrcoef, roc_auc_score

    out = {"val_loss": _focal_np(y, p, alpha, gamma), "val_mcc": float(matthews_corrcoef(y, p.argmax(1)))}
    b = (y == 2)
    out["val_auc_buy"] = float(roc_auc_score(b, p[:, 2])) if 0 < b.sum() < len(b) else float("nan")
    return out


def preflight(model, fd, recipe, probe: int = 256) -> float:
    """peak memory (GB) of one forward+backward on `probe` rows, scaled to the batch size; refuse over the budget"""
    mx, nn, _ = _mx()
    pi, t = fd.windows("train")
    n = min(probe, len(t))
    X = mx.array(fd.batch(pi[:n], t[:n]))
    Y = mx.array(np.eye(3, dtype=np.float32)[np.clip(fd.labels("train")[:n], 0, 2)])
    mx.reset_peak_memory()
    lg = nn.value_and_grad(model, lambda m, a, b: mx.mean(mx.sum(-b * mx.log(mx.clip(m(a), 1e-7, 1.0)), axis=1)))
    loss, g = lg(model, X, Y)
    mx.eval(loss, g)
    gb = mx.get_peak_memory() / 1e9 * max(1.0, recipe.batch_size / n)
    if gb > MEM_BUDGET_GB:
        raise MemoryRefused(f"estimated {gb:.1f} GB > budget {MEM_BUDGET_GB} GB")
    return round(gb, 2)


def train_fold(model, fd, recipe, seed: int, out: Path) -> dict:
    """train on fd's train rows, early-stop on its val rows, restore the best epoch, save weights; return the record"""
    from mlx.utils import tree_flatten
    from research.flh.recipe import class_weights, focal_params
    from utils.CustomLossMLX import multi_class_focal_loss_mlx

    mx, nn, optim = _mx()
    t0 = time.time()
    pi, t = fd.windows("train")
    ytr = fd.labels("train")
    if recipe.train_stride > 1:
        keep = np.arange(0, len(t), recipe.train_stride)
        pi, t, ytr = pi[keep], t[keep], ytr[keep]
    yva = fd.labels("val")
    w = class_weights(ytr) if recipe.class_weighting == "balanced" else \
        [1.0 if (ytr == c).any() else 0.0 for c in range(3)]
    alpha, gamma = focal_params(w, recipe.objective)
    loss_fn = multi_class_focal_loss_mlx(gamma=gamma, alpha_vector=alpha)
    mem = preflight(model, fd, recipe)

    def fwd(m, X, Y):
        loss = loss_fn(Y, m(X))
        extra = getattr(m, "extra_loss", None)
        if extra is not None:
            loss = loss + (extra() if callable(extra) else extra)
        return loss

    lg = nn.value_and_grad(model, fwd)
    pre, post = getattr(model, "pre_update", None), getattr(model, "post_update", None)
    min_ep = int(getattr(model, "min_epochs", 0))    # opt-in: no best-epoch tracking / early stop before this epoch
    opt = optim.Adam(learning_rate=recipe.lr)
    lr = recipe.lr
    mode_max = recipe.early_stop_metric != "val_loss"
    best, best_ep, best_state, since, plateau = (-np.inf if mode_max else np.inf), 0, None, 0, 0
    rng = np.random.default_rng(seed)
    eye = np.eye(3, dtype=np.float32)
    curves = []
    for ep in range(recipe.max_epochs):
        model.train()
        perm = rng.permutation(len(t))
        losses, nan_run = [], 0
        for i in range(0, len(perm), recipe.batch_size):
            b = perm[i:i + recipe.batch_size]
            if len(b) < 2:      # a 1-row tail batch: BatchNorm (MLP) cannot train on it; only ever the last batch
                continue
            X = mx.array(fd.batch(pi[b], t[b]))
            Y = mx.array(eye[ytr[b]])
            loss, g = lg(model, X, Y)
            g, norm = optim.clip_grad_norm(g, recipe.grad_clip)
            if pre is not None:     # opt-in (research/flh/carve.py): a model routing some gradients to its own step
                g = pre(g)
            lv, nv = float(loss.item()), float(norm.item())
            if not (np.isfinite(lv) and np.isfinite(nv)):
                nan_run += 1
                if nan_run >= 50:
                    break
                continue
            nan_run = 0
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state)
            if post is not None:    # opt-in: the model's own step, given training progress in epochs
                post(ep + (i + len(b)) / len(perm), lr)
            losses.append(lv)
        m = _metrics(yva, _probs(model, fd, "val"), alpha, gamma)
        m.update(epoch=ep + 1, train_loss=float(np.mean(losses)) if losses else float("nan"), lr=lr)
        curves.append(m)
        v = m[recipe.early_stop_metric]
        better = np.isfinite(v) and ((v > best) if mode_max else (v < best))
        if ep + 1 < min_ep:
            print(f"      ep {ep + 1:3d} loss {m['train_loss']:.4f} val_loss {m['val_loss']:.4f} "
                  f"mcc {m['val_mcc']:+.4f} auc_buy {m['val_auc_buy']:.4f} lr {lr:.1e} (before min_epochs)", flush=True)
            if nan_run >= 50:
                break
            continue
        if better:
            best, best_ep, since, plateau = v, ep + 1, 0, 0
            best_state = [(k, mx.array(a)) for k, a in tree_flatten(model.parameters())]
        else:
            since += 1
            plateau += 1
            if plateau >= recipe.plateau_patience and lr > recipe.lr_floor:
                lr = max(recipe.lr_floor, lr * recipe.plateau_factor)
                opt.learning_rate = lr
                plateau = 0
        print(f"      ep {ep + 1:3d} loss {m['train_loss']:.4f} val_loss {m['val_loss']:.4f} "
              f"mcc {m['val_mcc']:+.4f} auc_buy {m['val_auc_buy']:.4f} lr {lr:.1e}", flush=True)
        if since >= recipe.patience or nan_run >= 50:
            break
    if best_state is not None:
        model.load_weights(best_state)
    out.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(out / "weights.safetensors"))
    (out / "curves.json").write_text(json.dumps(curves))
    peak = mx.get_peak_memory() / 1e9
    return {"epochs_run": len(curves), "best_epoch": best_ep, "best_metric": float(best),
            "monitor": recipe.early_stop_metric, "alpha": alpha, "gamma": gamma, "class_weights": w,
            "loss_gap": (curves[best_ep - 1]["val_loss"] - curves[best_ep - 1]["train_loss"]) if best_ep else None,
            "seconds": round(time.time() - t0, 1), "preflight_gb": mem, "peak_gb": round(peak, 2)}


def predict_test(model, fd) -> np.ndarray:
    return _probs(model, fd, "test")
