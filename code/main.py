#!/usr/bin/env python3
import argparse
import os
import sys
import time
from pathlib import Path

import torch

CODE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = CODE_ROOT.parent
for path in (CODE_ROOT, REPOSITORY_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import setup_cfg
from trainer import SemantiCL
from semanticl.datasets import get_dataset, get_task_names, get_task_specs
from semanticl.utils import get_transform, set_random_seed


def resolve_repository_path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def validate_runtime(cfg):
    errors = []
    if not torch.cuda.is_available():
        errors.append("CUDA is not available; SemantiCL currently requires a GPU.")
    elif cfg.gpu_id < 0 or cfg.gpu_id >= torch.cuda.device_count():
        errors.append(
            f"GPU id {cfg.gpu_id} is invalid; "
            f"detected {torch.cuda.device_count()} GPU(s)."
        )

    dataset_root = Path(cfg.dataset_root)
    for task_name, dataset_class in get_task_specs(cfg):
        dataset_dir = dataset_root / dataset_class.dataset_dir
        if not dataset_dir.is_dir():
            errors.append(f"{task_name}: dataset directory not found: {dataset_dir}")

    description_dir = Path(cfg.description_dir)
    for task_name in get_task_names(cfg):
        description_file = description_dir / f"{task_name}.json"
        if not description_file.is_file():
            errors.append(f"Description file not found: {description_file}")

    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise RuntimeError(f"Runtime validation failed:\n{details}")

    print("Runtime validation passed.")
    print(f"  benchmark: {cfg.dataset}")
    print(f"  tasks: {', '.join(get_task_names(cfg))}")
    print(f"  dataset root: {cfg.dataset_root}")
    print(f"  CUDA device: {cfg.gpu_id}")


def prepare_cfg(args):
    config_path = Path(args.config_path).expanduser()
    if not config_path.is_absolute():
        config_path = REPOSITORY_ROOT / config_path
    args.config_path = str(config_path)

    cfg = setup_cfg(args)
    cfg.defrost()
    cfg.dataset_root = str(resolve_repository_path(cfg.dataset_root))
    cfg.description_dir = str(resolve_repository_path(cfg.description_dir))
    cfg.output_dir = str(resolve_repository_path(cfg.output_dir))
    if cfg.load_file:
        cfg.load_file = str(resolve_repository_path(cfg.load_file))
    cfg.command = " ".join(sys.argv)
    cfg.nb_task = -1
    cfg.freeze()
    return cfg


def run(cfg):
    torch.cuda.set_device(cfg.gpu_id)
    transform = get_transform(cfg)
    train_dataset, class_names, templates = get_dataset(
        cfg, split="train", transforms=transform
    )
    validation_dataset, _, _ = get_dataset(
        cfg, split="val", transforms=transform
    )
    test_dataset, _, _ = get_dataset(
        cfg, split="test", transforms=transform
    )

    cfg.defrost()
    cfg.nb_task = len(test_dataset)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    cfg.log_path = os.path.join(
        cfg.output_dir,
        timestamp,
        cfg.scenario,
        f"{cfg.dataset}{'-FS' if cfg.num_shots > 0 else ''}",
    )
    cfg.freeze()

    Path(cfg.log_path).mkdir(parents=True, exist_ok=True)
    Path(cfg.log_path, "config.yaml").write_text(
        cfg.dump(), encoding="utf-8"
    )
    print(cfg)

    set_random_seed(cfg.seed)
    trainer = SemantiCL(
        cfg,
        cfg.gpu_id,
        class_names,
        templates,
        load_file=cfg.load_file or None,
    )
    trainer.train_and_eval(
        {
            "train": train_dataset,
            "val": validation_dataset,
            "test": test_dataset,
        }
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="SemantiCL implementation"
    )
    parser.add_argument(
        "--config-path",
        default="code/configs/MTIL.yaml",
        help="configuration file, relative to the repository root",
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="use at most two batches per stage",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate CUDA, datasets, and descriptions without loading CLIP",
    )
    parser.add_argument(
        "opts",
        nargs=argparse.REMAINDER,
        help="YACS configuration overrides",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = prepare_cfg(args)
    validate_runtime(cfg)
    if not args.check:
        run(cfg)


if __name__ == "__main__":
    main()
