"""Run a short, synthetic IceCL pretraining and fine-tuning example."""

import argparse
import json
from pathlib import Path

import torch

from model import IceCL
from pretrain import Pretrainer


def demo(config, device, seed):
    torch.manual_seed(seed)
    model = IceCL(**config["model"]).to(device)
    trainer = Pretrainer(model, **config["pretraining"])
    b = trainer.batch_size
    # Dummy windows exercise the model without any data files.
    shape = (model.steps, model.channels)
    trainer.start_epoch()
    for batch in range(2):
        x = torch.rand(b, *shape, device=device)
        ids = torch.arange(b, device=device) + batch * b
        losses = trainer.step(x, ids)
        print("Pretraining", {k: round(v, 5) for k, v in losses.items()})

    del trainer
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), **config["fine_tuning"])
    labeled = torch.rand(8, *shape, device=device)
    targets = torch.arange(8, device=device) % max(2, model.outputs)
    optimizer.zero_grad(set_to_none=True)
    loss = model.supervised_loss(labeled, targets)
    loss.backward()
    optimizer.step()
    print("Fine-tuning loss", round(loss.item(), 5))
    model.eval()
    probabilities = model.predict_proba(torch.rand(4, *shape, device=device))
    print("Synthetic predictions", probabilities.tolist())
    return probabilities


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).parent / "configs" / "paper.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    demo(json.loads(args.config.read_text()), args.device, args.seed)
