"""Two-stage training: individual recordings → soundscape fine-tuning."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_recall_curve
from tqdm import tqdm

from .config import (
    PREPROC_DIR, MODEL_DIR, NUM_CLASSES, NUM_WORKERS,
    STAGE1_EPOCHS_MAX, STAGE1_EARLY_STOP_PATIENCE, STAGE1_LR,
    STAGE1_WEIGHT_DECAY, STAGE1_BATCH_SIZE, STAGE1_MIXUP_ALPHA,
    STAGE2_EPOCHS_MAX, STAGE2_EARLY_STOP_PATIENCE, STAGE2_LR_BACKBONE,
    STAGE2_LR_HEAD, STAGE2_WEIGHT_DECAY, STAGE2_BATCH_SIZE, STAGE2_MIXUP_ALPHA,
    COSINE_T0, COSINE_T_MULT,
)
from .dataset import PrecomputedMelDataset, PrecomputedSSDataset
from .model import BirdClassifier, wrap_compile
from .losses import AsymmetricLoss
from .utils import Timer


def _create_loader(dataset, batch_size, is_train):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=is_train,
        num_workers=NUM_WORKERS, persistent_workers=True if NUM_WORKERS > 0 else False,
        drop_last=is_train,
    )


# ── Evaluation ──────────────────────────────────────────────────────
def evaluate(model, loader, device):
    """Quick eval with global 0.5 threshold."""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for mel, label in loader:
            logits = model(mel.to(device))
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(label.cpu().numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    pred = (probs > 0.5).astype(int)
    return f1_score(labels, pred, average="macro", zero_division=0)


def evaluate_with_thresholds(model, loader, device):
    """Eval + per-class optimal thresholds via precision_recall_curve."""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for mel, label in loader:
            logits = model(mel.to(device))
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(label.cpu().numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)

    thresholds = np.full(NUM_CLASSES, 0.5, dtype=np.float32)
    for c in range(NUM_CLASSES):
        if labels[:, c].sum() == 0:
            continue
        precision, recall, thr = precision_recall_curve(labels[:, c], probs[:, c])
        with np.errstate(divide="ignore", invalid="ignore"):
            f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best = np.argmax(f1_scores)
        if best < len(thr):
            thresholds[c] = thr[best]

    pred = (probs > thresholds[None, :]).astype(int)
    f1 = f1_score(labels, pred, average="macro", zero_division=0)
    model.train()
    return f1, thresholds


# ── Stage 1: Individual recordings ──────────────────────────────────
def train_stage1(device="cpu"):
    timer = Timer()
    timer.start("stage1")

    print("\n" + "=" * 50)
    print("STAGE 1: Individual recording pretraining")
    print("=" * 50)

    mean = np.load(PREPROC_DIR / "mel_mean.npy")
    std = np.load(PREPROC_DIR / "mel_std.npy")

    train_ds = PrecomputedMelDataset(PREPROC_DIR / "train", is_train=True,
                                      mixup_alpha=STAGE1_MIXUP_ALPHA,
                                      global_mean=mean, global_std=std)
    val_ds = PrecomputedMelDataset(PREPROC_DIR / "val", is_train=False,
                                    mixup_alpha=0.0,
                                    global_mean=mean, global_std=std)

    train_loader = _create_loader(train_ds, STAGE1_BATCH_SIZE, is_train=True)
    val_loader = _create_loader(val_ds, STAGE1_BATCH_SIZE, is_train=False)

    model = BirdClassifier().to(device)
    model = wrap_compile(model)
    loss_fn = AsymmetricLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=STAGE1_LR,
                                   weight_decay=STAGE1_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=COSINE_T0, T_mult=COSINE_T_MULT,
    )

    best_f1 = 0.0
    patience = 0

    for epoch in range(1, STAGE1_EPOCHS_MAX + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{STAGE1_EPOCHS_MAX}")
        for mel, label in pbar:
            mel, label = mel.to(device), label.to(device)
            logits = model(mel)
            loss = loss_fn(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        val_f1 = evaluate(model, val_loader, device)
        avg_loss = train_loss / len(train_loader)
        print(f"  Epoch {epoch}: loss={avg_loss:.4f}  val_f1={val_f1:.4f}  time_left={timer.budget_left()/60:.1f}min")

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience = 0
            torch.save(model.state_dict(), MODEL_DIR / "stage1_best.pt")
        else:
            patience += 1
            if patience >= STAGE1_EARLY_STOP_PATIENCE:
                print(f"  Early stop at epoch {epoch}")
                break

    timer.stop("stage1")
    print(f"Stage 1 done. Best F1: {best_f1:.4f}  ({timer.elapsed('stage1')/60:.1f} min)")

    model.load_state_dict(torch.load(MODEL_DIR / "stage1_best.pt", map_location=device))
    return model


# ── Stage 2: Soundscape fine-tuning ─────────────────────────────────
def train_stage2(pretrained_model, device="cpu"):
    timer = Timer()
    timer.start("stage2")

    print("\n" + "=" * 50)
    print("STAGE 2: Soundscape fine-tuning")
    print("=" * 50)

    mean = np.load(PREPROC_DIR / "mel_mean.npy")
    std = np.load(PREPROC_DIR / "mel_std.npy")

    train_ds = PrecomputedSSDataset(PREPROC_DIR / "ss_train", is_train=True,
                                     mixup_alpha=STAGE2_MIXUP_ALPHA,
                                     global_mean=mean, global_std=std)
    val_ds = PrecomputedSSDataset(PREPROC_DIR / "ss_val", is_train=False,
                                   mixup_alpha=0.0,
                                   global_mean=mean, global_std=std)

    train_loader = _create_loader(train_ds, STAGE2_BATCH_SIZE, is_train=True)
    val_loader = _create_loader(val_ds, STAGE2_BATCH_SIZE, is_train=False)

    model = pretrained_model
    loss_fn = AsymmetricLoss()

    head_params = list(model.classifier.parameters()) + [model.gem.p]
    backbone_params = [p for n, p in model.named_parameters()
                       if not n.startswith("classifier") and n != "gem.p"]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": STAGE2_LR_BACKBONE},
        {"params": head_params, "lr": STAGE2_LR_HEAD},
    ], weight_decay=STAGE2_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2,
    )

    best_f1 = 0.0
    patience = 0
    best_thresholds = None

    for epoch in range(1, STAGE2_EPOCHS_MAX + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{STAGE2_EPOCHS_MAX}")
        for mel, label in pbar:
            mel, label = mel.to(device), label.to(device)
            logits = model(mel)
            loss = loss_fn(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        val_f1, thresholds = evaluate_with_thresholds(model, val_loader, device)
        avg_loss = train_loss / len(train_loader)
        print(f"  Epoch {epoch}: loss={avg_loss:.4f}  val_f1={val_f1:.4f}  time_left={timer.budget_left()/60:.1f}min")

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience = 0
            best_thresholds = thresholds
            torch.save(model.state_dict(), MODEL_DIR / "stage2_best.pt")
            np.save(MODEL_DIR / "thresholds.npy", thresholds)
        else:
            patience += 1
            if patience >= STAGE2_EARLY_STOP_PATIENCE:
                print(f"  Early stop at epoch {epoch}")
                break

    timer.stop("stage2")
    print(f"Stage 2 done. Best F1: {best_f1:.4f}  ({timer.elapsed('stage2')/60:.1f} min)")

    model.load_state_dict(torch.load(MODEL_DIR / "stage2_best.pt", map_location=device))
    return model, best_thresholds
