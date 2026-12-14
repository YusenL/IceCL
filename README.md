# IceCL

Core PyTorch implementation of **IceCL: Adaptive Spectral-Temporal Contrastive Learning for SCADA-Based Wind Turbine Blade Icing Detection under Label Scarcity and Class Imbalance**.

IceCL learns from unlabeled sensor windows in two domains. Adaptive Spectral-Temporal Augmentation (ASTA) builds positive views. Negative Pool Contrastive Learning (NPCL) supplements in-batch negatives with atypical windows. Supervised fine-tuning updates both encoders and a classification head.

## Run

Use Python 3.9 or later with a compatible PyTorch installation.

```bash
python -m pip install -r requirements.txt
python main.py --config configs/paper.json
python -m unittest discover -s tests -v
```

The CPU demo generates synthetic records, runs two unlabeled updates, fine-tunes on a stratified 5% subset for one step and prints four probabilities. Use `--device cuda` for a CUDA-enabled installation. The demo checks the computation with randomly initialized weights. The release contains no turbine records, trained checkpoints or benchmark scripts.

## Structure

| Manuscript | Source | Implementation |
| --- | --- | --- |
| IV-C | [asta.py](asta.py) | Complementary binary masks, separate transformations, straight-through gradients and all three augmentation losses |
| IV-D | [model.py](model.py) | Temporal dilated convolutions, four spectral bands, phase-preserving reconstruction and multiscale pooling |
| IV-D, Algorithm 1 | [npcl.py](npcl.py) | Coefficient-of-variation ranking, cumulative cosine similarity, bounded pools and InfoNCE |
| IV-C/D | [pretrain.py](pretrain.py) | Alternating updates of the view generators and the two encoders |
| IV-E | [model.py](model.py) | Feature concatenation, two ReLU layers and supervised prediction |
| V-A, Table I | [scada.py](scada.py) | Ordered list of 26 channels, scaling, chronological splits, window labels and stratified sampling |
| V-A | [configs/paper.json](configs/paper.json) | Main SCADA settings and reference widths |
| | [tests](tests) | Synthetic checks for the model, losses, data preparation and pool updates |

## Inputs and training

Use one turbine at a time. Supply retained, finite rows in chronological order at the nominal 7-second interval. The channel order is defined in [SCADA_COLUMNS](scada.py). The helper accepts a tensor of shape `[records, 26]` and a binary label vector of shape `[records]`. It performs no interpolation or imputation.

```python
from scada import prepare_scada, stratified_indices

splits = prepare_scada(values, labels)
x, y = splits["train"]
labeled = stratified_indices(y, fraction=0.05, seed=0)
```

The archived protocol scales each channel to [0, 1] using all retained records of that turbine. This uses extrema from later records. For prospective evaluation, fit the scaler on training data alone. The helper moves the 60% and 80% cuts to avoid splitting continuous icing events, excludes 32 records on each side of each cut, then forms 32-step windows with stride 16. A single icing record makes a window positive.

- Pass `[batch, steps, channels]` tensors and distinct integer window IDs to `Pretrainer.step`. Use full batches of 128, sample each training window at most once per epoch and call `start_epoch()` before each pass. The pretraining updates consume no class labels.
- Each branch uses all channels for encoding. Candidate scoring uses the 13 channels with highest batch CV. The eight lowest-scoring windows update each 256-entry pool before the loss. Stored embeddings and admission scores remain fixed. Matching window IDs are excluded from the negatives.
- Use `IceCL.supervised_loss` for joint fine-tuning and `IceCL.predict_proba` for inference. The binary loss combines sigmoid and BCE in a stable logits formulation. Setting `outputs` to a class count greater than one enables cross-entropy and softmax for multiclass classification. ASTA and the pools are used only during pretraining.

## Implementation choices

This repository implements the method in Section IV. Where the manuscript leaves dimensions open, this configuration uses a 16-unit mask embedding, 64 projection channels, 128 pooled features per branch and hidden layers of 26 and 13 units. The resulting inference network has 210,971 parameters. The hardware measurements in Section VI used a different configuration.

The temporal extractor uses residual dilated layers. The spectral extractor splits the 17 real FFT bins into groups of 5, 4, 4 and 4. Each band maps back to 26 nonnegative magnitudes before the original phases are restored. Parallel convolutions use left padding and their outputs are concatenated and averaged over time.

For candidate scoring we compare the temporal means of the selected channels. The two InfoNCE losses use augmented in-batch keys, stored original keys and temperature 1. The loss function sums over anchors. The optimizer uses the corresponding batch mean. See [main.py](main.py) for the training and inference interfaces.
