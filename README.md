# BirdCLEF 2026 — Bird Species Classification from Audio

Kaggle Code Competition: CPU Notebook ≤ 90 min, no internet, 16 GB RAM.

## Versions

| Version | Tag | Key Change | Status |
|---------|-----|------------|--------|
| v1 | `v1.0-framework` | Modular src/ framework, B3, 32kHz, multi-process preprocessing | Superseded |
| v2 | `v2.0-notebook` | Single .ipynb, B0, 16kHz, serial preprocessing | Memory crash |
| v3 | `v3.0-memory-safe` | No preprocessing, segment-only loading, pure numpy mel | **Current** |

## Quick Start (v3)

Upload `birdclef-2026.ipynb` to Kaggle, attach the BirdCLEF 2026 dataset, and run.

## Design Evolution

See [CHANGELOG.md](CHANGELOG.md) for full per-version rationale.
