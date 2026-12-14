# IceCL

Core implementation of **IceCL: Adaptive Spectral-Temporal Contrastive Learning for SCADA-Based Wind Turbine Blade Icing Detection under Label Scarcity and Class Imbalance**

## Structure

- `model.py` — Temporal and spectral encoders and classification head.
- `asta.py` — Adaptive Spectral-Temporal Augmentation (ASTA).
- `npcl.py` — Negative Pool Contrastive Learning (NPCL).
- `pretrain.py` — Alternating updates for ASTA and the encoders.
- `scada.py` — SCADA channel order and windowing.
- `main.py` — Demo with synthetic inputs.
- `configs/paper.json` — Model and training settings.
- `tests/` — Unit tests.

## Installation

Python 3.9 or later.

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py --config configs/paper.json
python -m unittest discover -s tests -v
```

The demo runs pretraining, fine-tuning and inference on synthetic SCADA windows. The repository does not include turbine data or trained weights.
