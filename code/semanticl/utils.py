from pathlib import Path
import random

import numpy as np
import torch

from clip import clip


def cosine_schedule_warmup(
    total_step,
    value,
    final_value=0,
    warmup_step=0,
    warmup_value=0,
):
    if warmup_step > 0:
        warmup_schedule = np.linspace(
            warmup_value, value, warmup_step + 2
        )[1:-1]
    else:
        warmup_schedule = np.array([])
    steps = np.arange(total_step - warmup_step)
    schedule = final_value + 0.5 * (value - final_value) * (
        1 + np.cos(np.pi * steps / len(steps))
    )
    schedule = np.concatenate((warmup_schedule, schedule))
    if len(schedule) != total_step:
        raise RuntimeError("Invalid learning-rate schedule length.")
    return schedule


class build_cosine_scheduler:
    def __init__(self, optimizer, lr, total_step, lr_warmup_step=0):
        self.lrs = cosine_schedule_warmup(
            total_step,
            lr,
            final_value=lr * 1e-3,
            warmup_step=lr_warmup_step,
            warmup_value=0,
        )
        self.optimizer = optimizer
        self.lr = 0

    def step(self, index):
        self.lr = self.lrs[index]
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.lr


def get_transform(cfg):
    return clip._transform(cfg.input_size[0])


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cal_MTIL_metrics(acc_list):
    acc_list = np.asarray(acc_list) * 100
    average = acc_list.mean(axis=0)
    last = np.asarray(acc_list[-1, :])
    transfer = np.asarray(
        [
            np.mean([acc_list[j, i] for j in range(i)])
            for i in range(1, acc_list.shape[1])
        ]
    )

    def rounded_mean(values):
        return np.around(values.mean(), decimals=1) if len(values) else -1

    def rounded_list(values):
        return [np.around(value, decimals=1) for value in values]

    return {
        "transfer": {"transfer": rounded_list(transfer)},
        "avg": {"avg": rounded_list(average)},
        "last": {"last": rounded_list(last)},
        "results_mean": {
            "transfer": rounded_mean(transfer),
            "avg": rounded_mean(average),
            "last": rounded_mean(last),
        },
    }


def log_trainable_params(model, cfg, verbose=True):
    enabled = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    trainable_elements = sum(parameter.numel() for _, parameter in enabled)
    message = (
        f"Trainable parameters: {len(enabled)} tensors, "
        f"{trainable_elements:,} scalar values."
    )
    if verbose:
        print(message)
    output_file = Path(cfg.log_path, "output.txt")
    with output_file.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
