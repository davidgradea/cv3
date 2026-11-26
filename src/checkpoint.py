"""Salvarea si incarcarea progresului antrenarii (pentru reluarea antrenarii)."""
import random

import numpy as np
import torch


def get_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # Starile RNG trebuie sa fie ByteTensor pe CPU (map_location le poate muta pe GPU)
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_f1, history, seed):
    torch.save({
        "epoch": epoch,  # ultima epoca terminata
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_f1": best_f1,
        "history": history,
        "seed": seed,
        "rng_state": get_rng_state(),
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, device="cpu"):
    """Incarca checkpoint-ul in obiectele date si returneaza dictionarul complet."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if optimizer is not None:
        set_rng_state(ckpt["rng_state"])
    return ckpt
