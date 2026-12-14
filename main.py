"""Run a short, synthetic IceCL pretraining and fine-tuning example."""

import argparse
import json
from pathlib import Path

import torch

from model import IceCL
from pretrain import Pretrainer
from scada import prepare_scada, stratified_indices


def demo(config, device, seed):
    torch.manual_seed(seed)
    model = IceCL(**config["model"]).to(device)
    trainer = Pretrainer(model, **config["pretraining"])
    b = trainer.batch_size
    # Generate retained SCADA rows for one turbine. No files or downloads needed.
    n = (2 * b + 12) * config["preprocessing"]["stride"] * 2
    values = torch.rand(n, model.channels)
    record_labels = (torch.arange(n) % 700 < 56).float()
    splits = prepare_scada(values, record_labels, window=model.steps, **config["preprocessing"])
    train_x, train_y = splits["train"]
    if len(train_x) < 2 * b:
        raise ValueError("The example needs at least two complete pretraining batches.")
    trainer.start_epoch()
    for ids in torch.randperm(len(train_x))[:2 * b].split(b):
        losses = trainer.step(train_x[ids].to(device), ids.to(device))
        print("Pretraining", {k: round(v, 5) for k, v in losses.items()})

    # ASTA and the pools are unnecessary after pretraining.
    del trainer
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), **config["fine_tuning"])
    idx = stratified_indices(train_y, 0.05, seed)
    optimizer.zero_grad(set_to_none=True)
    loss = model.supervised_loss(train_x[idx].to(device), train_y[idx].to(device))
    loss.backward()
    optimizer.step()
    print("Fine-tuning BCE", round(loss.item(), 5))
    model.eval()
    probabilities = model.predict_proba(splits["val"][0][:4].to(device))
    print("Synthetic icing probabilities", probabilities.flatten().tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).parent / "configs" / "paper.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    demo(json.loads(args.config.read_text()), args.device, args.seed)
