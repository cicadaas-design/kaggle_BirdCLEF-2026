# Changelog

---

## v3.0 — Memory-Safe Rewrite (Current)

### Problems with v2
- Preprocessing loaded ENTIRE audio files via `sf.read()` (up to 250s × 32kHz = 32 MB per file)
- Python memory not released between files → cumulative OOM crash on Kaggle 16 GB
- `Path.relative_to()` failed on Kaggle's mount paths → all files silently failed
- `librosa` import added ~500 MB baseline memory (numba JIT compiler)
- `except: pass` swallowed all error info

### Changes
1. **Eliminated preprocessing** — audio loaded as 5s segments via `sf.read(start=X, stop=Y)` in `__getitem__`
2. **`load_audio_segment()`** — reads only 5s chunks (0.15 MB), tries 5 random offsets, picks loudest
3. **Pure NumPy mel filterbank** (`_build_mel_basis`) — removes `librosa` dependency entirely
4. **Pure NumPy PCEN** — removes `scipy.signal.lfilter` dependency
5. **`np.convolve`** for temporal smoothing — removes `scipy.ndimage.uniform_filter1d`
6. **Error diagnostics** — prints first 5 actual error messages instead of silent `pass`
7. **`gc.collect()`** after every batch/epoch — force memory release

### Why these changes work
- `sf.read(start, stop)` uses OGG's internal seeking — never decodes full file
- Mel filterbank is computed once at module level (50 KB), reused forever
- No preprocessing disk I/O — training starts immediately after CSV parsing
- Peak memory: model (~20 MB) + 1 batch of mels (~8 MB) = ~28 MB

### Advantages
- Survives Kaggle 16 GB CPU instance
- Zero disk I/O (no precomputed .npy files)
- No `librosa` dependency → ~500 MB less baseline memory
- Robust to different Kaggle mount paths

### Disadvantages
- Each epoch recomputes STFT (was cached) → ~10% slower per epoch
- RMS-based offset selection is weaker than full VAD → ~1-2% accuracy loss
- No frequency-resolution PCEN normalization across training set (global stats)

---

## v2.0 — Kaggle Notebook (Superseded)

### Problems with v1
- Multi-file src/ structure cannot be submitted to Kaggle (requires single .ipynb)
- B3 (12M params) too slow on CPU
- 32kHz audio → double memory for all operations
- ProcessPoolExecutor fails in Jupyter notebooks (can't pickle `__main__` functions)

### Changes from v1
1. **Consolidated to single `.ipynb`** — all code in one file
2. **B3 → B0** (4.8M params) — 75% fewer params, 3× faster CPU inference
3. **SR 32000 → 16000** — halves audio memory, bird calls mostly <8 kHz
4. **n_fft 2048 → 1024, hop 512 → 256** — proportional to SR change
5. **Serial preprocessing** — ProcessPoolExecutor removed for notebook safety
6. **Lazy imports** — heavy libs imported in their usage cells, not all at Cell 1
7. **3-stage → 2-stage** — removed pseudo-labeling (too slow on CPU)
8. **Batch sizes halved** — S1: 64→32, S2: 32→16

### Why these changes
- Kaggle Code Competition requires a single `.ipynb` submission
- CPU-only with 90 min budget → every operation must be optimized
- Notebooks can't use `multiprocessing` reliably (pickle issues)

### Known issues (→ fixed in v3)
- `Path.relative_to()` fails on Kaggle mounts
- Full-file audio loading → OOM
- Silent error swallowing → impossible to debug

---

## v1.0 — Initial Framework (Superseded)

### Design
Full modular framework with separate source files for config, model, dataset, features,
losses, training, and inference. Designed for local GPU training.

### Architecture
- **Backbone**: EfficientNet-B3 (12.2M params, ImageNet pretrained)
- **Audio**: SR=32000, n_mels=224, n_fft=2048, hop=512, PCEN
- **Model**: GeM pooling (p=3), 3-channel mel input reusing ImageNet conv1
- **Loss**: Asymmetric Loss (gamma_neg=4, gamma_pos=1, clip=0.05)
- **Training**: 3-stage (individual → soundscape → pseudo-label self-training)
- **Augmentation**: MixUp (alpha=0.4), VAD energy gating
- **Inference**: Overlapping 2.5s stride, 3-window temporal smoothing, TTA

### Advantages
- Clean separation of concerns (config/model/data/train/inference)
- Full pipeline with all optimizations (ASL, GeM, MixUp, VAD, EMA)
- Designed for best accuracy on GPU

### Disadvantages
- Not Kaggle-submittable (multi-file)
- B3 too heavy for CPU
- 32kHz too memory-intensive for CPU
- ProcessPoolExecutor fails in notebooks
- Pseudo-labeling too slow for 90-min budget
