"""All configurable parameters for BirdCLEF 2026 (CPU ≤ 90 min)."""
import os
from pathlib import Path

# HuggingFace mirror for China mainland (Kaggle ignores this env var)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ── Paths ──────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT
TRAIN_CSV = DATA_DIR / "train.csv"
TAXONOMY_CSV = DATA_DIR / "taxonomy.csv"
TRAIN_AUDIO_DIR = DATA_DIR / "train_audio"
TRAIN_SS_DIR = DATA_DIR / "train_soundscapes"
TRAIN_SS_LABELS = DATA_DIR / "train_soundscapes_labels.csv"
TEST_SS_DIR = DATA_DIR / "test_soundscapes"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"
PREPROC_DIR = ROOT / "precomputed_mels"
OUTPUT_DIR = ROOT / "output"
MODEL_DIR = OUTPUT_DIR / "models"

for d in [OUTPUT_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Audio ───────────────────────────────────────────────────────────
SR = 32000
SEGMENT_SEC = 5
SEGMENT_LEN = SR * SEGMENT_SEC  # 160000

# ── Mel spectrogram (reduced resolution for CPU) ────────────────────
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128                  # down from 224 — ~43% less compute
FMIN = 50
FMAX = 16000
MEL_DTYPE = "float16"         # halve disk usage & load time

# ── PCEN ────────────────────────────────────────────────────────────
PCEN_GAIN = 0.98
PCEN_BIAS = 2.0
PCEN_ALPHA = 0.8
PCEN_DELTA = 1.0
PCEN_R = 0.5

# ── VAD ─────────────────────────────────────────────────────────────
VAD_THRESHOLD_RATIO = 0.3
VAD_FRAME_LENGTH = 2048
VAD_HOP_LENGTH = 512

# ── Model ───────────────────────────────────────────────────────────
BACKBONE = "efficientnet_b0"  # B0 instead of B3 — 75% fewer params
PRETRAINED = True             # Kaggle pre-cached weights
IN_CHANNELS = 3               # replay mel to 3ch → reuse ImageNet conv1
NUM_CLASSES = 206
GEM_P = 3.0
DROPOUT = 0.3
CLASSIFIER_HIDDEN = 512        # B0 outputs 1280-d features

# ── Training data sampling ──────────────────────────────────────────
MAX_SAMPLES_PER_SPECIES = 100
TOTAL_TARGET_SAMPLES = 15000
FALLBACK_MAX_PER_SPECIES = 50
FALLBACK_TOTAL_TARGET = 10000

# ── Stage 1: individual recordings ──────────────────────────────────
STAGE1_EPOCHS_MAX = 15
STAGE1_EARLY_STOP_PATIENCE = 5
STAGE1_LR = 1e-3
STAGE1_WEIGHT_DECAY = 0.01
STAGE1_BATCH_SIZE = 64
STAGE1_MIXUP_ALPHA = 0.2

# ── Stage 2: soundscape fine-tuning ─────────────────────────────────
STAGE2_EPOCHS_MAX = 15
STAGE2_EARLY_STOP_PATIENCE = 7
STAGE2_LR_BACKBONE = 1e-5
STAGE2_LR_HEAD = 1e-4
STAGE2_WEIGHT_DECAY = 0.01
STAGE2_BATCH_SIZE = 32
STAGE2_MIXUP_ALPHA = 0.2

# ── Loss (ASL) ──────────────────────────────────────────────────────
ASL_GAMMA_NEG = 4
ASL_GAMMA_POS = 1
ASL_CLIP = 0.05

# ── Scheduler ───────────────────────────────────────────────────────
COSINE_T0 = 10
COSINE_T_MULT = 2

# ── CPU optimisation ────────────────────────────────────────────────
NUM_THREADS = 4              # match Kaggle vCPUs
NUM_WORKERS = 2              # DataLoader parallel I/O
NUM_PREPROC_WORKERS = 4     # parallel mel pre-computation
USE_TORCH_COMPILE = True     # try torch.compile, fallback if unavailable
TORCH_COMPILE_MODE = "reduce-overhead"

# ── Inference ───────────────────────────────────────────────────────
INFERENCE_STRIDE_SEC = 5     # non-overlapping
TEMPORAL_SMOOTH_WINDOW = 3   # moving-average window (near-zero cost)
INFERENCE_BATCH_SIZE = 64    # batch all windows from one file

# ── Validation ──────────────────────────────────────────────────────
VAL_SPLIT_RATIO = 0.15
