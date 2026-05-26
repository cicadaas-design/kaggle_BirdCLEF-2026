"""
Parallel pre-computation of all Mel spectrograms.

Key optimisation: ProcessPoolExecutor on 4 cores cuts preproc from ~20 min to ~5 min.
Each worker uses compute_mel_mono() which is a self-contained function — no shared state.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.model_selection import StratifiedShuffleSplit

from .config import (
    TRAIN_CSV, TRAIN_AUDIO_DIR, TRAIN_SS_DIR, TRAIN_SS_LABELS,
    PREPROC_DIR, SR, SEGMENT_LEN, MEL_DTYPE, N_MELS,
    MAX_SAMPLES_PER_SPECIES, TOTAL_TARGET_SAMPLES,
    FALLBACK_MAX_PER_SPECIES, FALLBACK_TOTAL_TARGET,
    NUM_PREPROC_WORKERS, VAL_SPLIT_RATIO, NUM_CLASSES,
)
from .utils import load_audio, build_label_map, labels_to_multihot
from .features import VAD, compute_mel_mono


# ── Per-file worker ─────────────────────────────────────────────────
def _preprocess_one_file(args) -> tuple:
    """Standalone worker (runs in child process)."""
    filepath, output_dir = args
    try:
        audio = load_audio(filepath, SR)
        vad = VAD()
        segment = vad.random_crop_active(audio, SEGMENT_LEN)
        pcen = compute_mel_mono(segment)  # (N_MELS, T)

        rel = Path(filepath).relative_to(TRAIN_AUDIO_DIR)
        out_path = Path(output_dir) / rel.with_suffix(".npy")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, pcen.astype(MEL_DTYPE))

        band_mean = pcen.mean(axis=1)  # (N_MELS,)
        return (True, str(rel), band_mean)
    except Exception as e:
        return (False, str(filepath), str(e))


def _preprocess_ss_segment(args) -> tuple:
    """Worker for a single soundscape segment."""
    (filepath, start_sample, end_sample, label_str, output_path) = args
    try:
        audio = load_audio(filepath, SR)
        segment = audio[start_sample:end_sample]
        if len(segment) < SEGMENT_LEN:
            segment = np.pad(segment, (0, SEGMENT_LEN - len(segment)), mode="reflect")
        else:
            segment = segment[:SEGMENT_LEN]
        pcen = compute_mel_mono(segment)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, pcen.astype(MEL_DTYPE))
        return (True, output_path, None)
    except Exception as e:
        return (False, output_path, str(e))


# ── Main preprocessing pipeline ─────────────────────────────────────
def run_preprocessing():
    """Pre-compute all mels with parallel workers. Creates PREPROC_DIR/ structure."""

    (PREPROC_DIR / "train").mkdir(parents=True, exist_ok=True)
    (PREPROC_DIR / "val").mkdir(parents=True, exist_ok=True)
    (PREPROC_DIR / "ss_train").mkdir(parents=True, exist_ok=True)
    (PREPROC_DIR / "ss_val").mkdir(parents=True, exist_ok=True)

    # 1. Label map
    label_to_idx = build_label_map(TRAIN_CSV)
    df_train = pd.read_csv(TRAIN_CSV)

    # 2. Stratified sampling
    try:
        sampled_rows = _stratified_sample(df_train, MAX_SAMPLES_PER_SPECIES, TOTAL_TARGET_SAMPLES)
    except Exception:
        print(f"Large-sample sampling failed, falling back to {FALLBACK_TOTAL_TARGET}")
        sampled_rows = _stratified_sample(df_train, FALLBACK_MAX_PER_SPECIES, FALLBACK_TOTAL_TARGET)
    print(f"Sampled {len(sampled_rows)} individual recordings for training")

    # 3. Species-stratified train/val split
    train_rows, val_rows = _stratified_split(sampled_rows, "primary_label", VAL_SPLIT_RATIO)
    print(f"Train: {len(train_rows)}, Val: {len(val_rows)}")

    # 4. Parallel precompute individual recordings
    print(f"Pre-computing mels with {NUM_PREPROC_WORKERS} workers ...")
    train_tasks = [(str(TRAIN_AUDIO_DIR / r.filename), str(PREPROC_DIR / "train")) for r in train_rows]
    val_tasks = [(str(TRAIN_AUDIO_DIR / r.filename), str(PREPROC_DIR / "val")) for r in val_rows]
    all_tasks = train_tasks + val_tasks

    band_means = []
    n_ok = 0
    with ProcessPoolExecutor(max_workers=NUM_PREPROC_WORKERS) as ex:
        futures = [ex.submit(_preprocess_one_file, t) for t in all_tasks]
        for f in as_completed(futures):
            ok, path, result = f.result()
            if ok:
                n_ok += 1
                band_means.append(result)
            else:
                print(f"  FAILED: {path}: {result}")
    print(f"  {n_ok}/{len(all_tasks)} audio files pre-computed")

    # 5. Global mel stats
    global_mean = np.stack(band_means).mean(axis=0)  # (N_MELS,)
    global_std = np.stack(band_means).std(axis=0)
    np.save(PREPROC_DIR / "mel_mean.npy", global_mean)
    np.save(PREPROC_DIR / "mel_std.npy", global_std)
    print(f"Global mel stats saved: mean range [{global_mean.min():.3f}, {global_mean.max():.3f}]")

    # 6. Also save labels alongside mels
    _save_labels(train_rows, PREPROC_DIR / "train", label_to_idx)
    _save_labels(val_rows, PREPROC_DIR / "val", label_to_idx)

    # 7. Soundscape segments
    ss_df = pd.read_csv(TRAIN_SS_LABELS)
    ss_files = sorted(ss_df["filename"].unique())
    np.random.default_rng(42).shuffle(ss_files)
    split_idx = int(len(ss_files) * (1 - VAL_SPLIT_RATIO))
    ss_train_files = set(ss_files[:split_idx])
    ss_val_files = set(ss_files[split_idx:])
    print(f"Soundscape split: {len(ss_train_files)} train / {len(ss_val_files)} val files")

    ss_tasks = []
    for _, row in ss_df.iterrows():
        fname = row["filename"]
        filepath = str(TRAIN_SS_DIR / fname)
        if not Path(filepath).exists():
            continue
        split = "ss_train" if fname in ss_train_files else "ss_val"
        start_sec = _parse_timestamp(row["start"])
        end_sec = _parse_timestamp(row["end"])
        start_sample = start_sec * SR
        end_sample = end_sec * SR
        label_str = str(row["primary_label"])
        out_path = str(PREPROC_DIR / split / f"{fname}_{row['start'].replace(':','')}_{row['end'].replace(':','')}.npy")
        ss_tasks.append((filepath, start_sample, end_sample, label_str, out_path))

    n_ss = 0
    with ProcessPoolExecutor(max_workers=NUM_PREPROC_WORKERS) as ex:
        futures = [ex.submit(_preprocess_ss_segment, t) for t in ss_tasks]
        for f in as_completed(futures):
            ok, path, _ = f.result()
            if ok:
                n_ss += 1
    print(f"  {n_ss}/{len(ss_tasks)} soundscape segments pre-computed")

    # Save SS labels
    _save_ss_labels(ss_df, ss_train_files, ss_val_files, PREPROC_DIR, label_to_idx)

    return label_to_idx


# ── Helper: stratified sampling ─────────────────────────────────────
def _stratified_sample(df, max_per_group, total_target):
    """Sample at most max_per_group per species, aiming for total_target rows."""
    groups = df.groupby("primary_label")
    sampled = []
    for label, grp in groups:
        n = min(len(grp), max_per_group)
        sampled.append(grp.sample(n=n, random_state=42))
    merged = pd.concat(sampled, ignore_index=True)
    if len(merged) > total_target:
        merged = merged.sample(n=total_target, random_state=42)
    return merged


def _stratified_split(df, group_col, val_ratio):
    """StratifiedShuffleSplit by species."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
    train_idx, val_idx = next(splitter.split(df, df[group_col]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def _parse_timestamp(ts: str) -> int:
    """'HH:MM:SS' → total seconds."""
    parts = ts.strip().split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def _save_labels(rows, out_dir, label_to_idx):
    """Save multi-hot label .npy for each audio row (with secondary_labels soft targets)."""
    for _, row in rows.iterrows():
        label = labels_to_multihot(str(row["primary_label"]), label_to_idx, NUM_CLASSES)
        sec = str(row.get("secondary_labels", ""))
        if sec and sec not in ("[]", "", "nan"):
            for lbl in sec.strip("[]").split(","):
                lbl = lbl.strip().strip("'\"")
                if lbl in label_to_idx:
                    idx = label_to_idx[lbl]
                    if idx < NUM_CLASSES and label[idx] == 0:
                        label[idx] = 0.1
        rel = Path(row["filename"]).with_suffix(".npy")
        np.save(out_dir / (rel.name.replace(".npy", "_label.npy")), label)


def _save_ss_labels(ss_df, train_files, val_files, preproc_dir, label_to_idx):
    """Save labels for pre-computed soundscape segments."""
    for _, row in ss_df.iterrows():
        fname = row["filename"]
        if not Path(TRAIN_SS_DIR / fname).exists():
            continue
        split = "ss_train" if fname in train_files else "ss_val"
        label = labels_to_multihot(str(row["primary_label"]), label_to_idx, NUM_CLASSES)
        stem = f"{fname}_{row['start'].replace(':','')}_{row['end'].replace(':','')}"
        np.save(preproc_dir / split / f"{stem}_label.npy", label)
