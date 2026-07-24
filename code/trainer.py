import json
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from continuum.metrics import Logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from semanticl.datasets import get_task_names, parse_sample
from semanticl.utils import (
    build_cosine_scheduler,
    cal_MTIL_metrics,
    log_trainable_params,
)

from model import (
    ConceptualPromptBank,
    ConceptualPrototypeMemory,
    SemantiCLModel,
    load_clip_models,
)


class SemantiCL:
    def __init__(self, cfg, device, class_names, templates, load_file=None):
        del templates
        self.cfg = cfg
        self.device = torch.device(f"cuda:{int(device)}")
        self.task_names = get_task_names(cfg)

        print(f"Loading CLIP (backbone: {cfg.model_backbone_name})")
        (
            adapted_clip,
            original_clip,
            vision_adapters,
            text_adapters,
        ) = load_clip_models(cfg, len(self.task_names))
        adapted_clip.to(self.device)
        original_clip.to(self.device)

        print("Building conceptual prompts and prototype memory")
        prompt_bank = ConceptualPromptBank(
            self.task_names,
            class_names,
            cfg.description_dir,
        )
        prototype_memory = ConceptualPrototypeMemory.build(
            prompt_bank,
            original_clip,
            self.device,
        )
        self.model = SemantiCLModel(
            cfg,
            adapted_clip,
            original_clip,
            vision_adapters,
            text_adapters,
            prompt_bank,
            prototype_memory,
        ).to(self.device)
        self.vision_adapters = vision_adapters
        self.text_adapters = text_adapters

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        if load_file:
            self.load_model(load_file=load_file)

    def _write_log(self, message):
        print(message)
        with Path(self.cfg.log_path, "output.txt").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(message + "\n")

    def _checkpoint_state(self, task_id):
        state = {}
        for name, parameter in self.model.named_parameters():
            match = re.search(r"adapters\.task(\d+)_", name)
            if match and int(match.group(1)) <= task_id:
                state[name] = parameter.detach().cpu()
        for name, buffer in self.model.named_buffers():
            if name in {"means", "covars", "task_learnt"}:
                state[name] = buffer.detach().cpu()
        return {
            "format_version": "semanticl-cpm-v1",
            "task_id": int(task_id),
            "model": state,
        }

    def save_model(self, task_id):
        checkpoint_dir = Path(self.cfg.log_path, "ckpt")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = checkpoint_dir / f"task_{task_id}.pt"
        torch.save(self._checkpoint_state(task_id), path)
        return path

    def load_model(self, task_id=None, load_file=None):
        if load_file is None:
            load_file = Path(self.cfg.log_path, "ckpt", f"task_{task_id}.pt")
        load_file = Path(load_file)
        if not load_file.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {load_file}")

        checkpoint = torch.load(load_file, map_location="cpu")
        if checkpoint.get("format_version") != "semanticl-cpm-v1":
            raise ValueError(
                "This is not a SemantiCL CPM checkpoint: "
                f"{load_file}"
            )
        incompatible = self.model.load_state_dict(
            checkpoint["model"], strict=False
        )
        unexpected = list(incompatible.unexpected_keys)
        if unexpected:
            raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
        self._write_log(f"Loaded checkpoint: {load_file}")
        return load_file

    def get_dataloader(self, dataset, task_id, is_train):
        return DataLoader(
            dataset[task_id],
            batch_size=int(self.cfg.SEMANTICL.optim.batch_size),
            shuffle=is_train,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
        )

    @torch.no_grad()
    def _fit_gaussian(self, train_loader, task_id):
        features = []
        for batch_index, sample in enumerate(train_loader):
            if self.cfg.debug_flag and batch_index >= 2:
                break
            images = sample[0].to(self.device)
            features.append(self.model.encode_query(images).float())
        features = torch.cat(features, dim=0)
        mean = features.mean(dim=0)
        if features.shape[0] > 1:
            delta = features - mean
            covariance = delta.t() @ delta / (features.shape[0] - 1)
        else:
            covariance = torch.zeros(
                mean.numel(), mean.numel(), device=self.device
            )
        covariance += torch.eye(
            covariance.shape[0], device=self.device
        ) * 1e-4
        self.model.means[task_id].copy_(mean)
        self.model.covars[task_id].copy_(covariance)
        self.model.task_learnt.fill_(
            max(int(self.model.task_learnt.item()), task_id + 1)
        )

    def _build_optimizer(self, train_loader):
        parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if self.cfg.SEMANTICL.optim.name != "SGD":
            raise NotImplementedError(
                "This configuration currently supports SGD only."
            )
        optimizer = torch.optim.SGD(
            parameters,
            lr=self.cfg.SEMANTICL.optim.lr,
            weight_decay=self.cfg.SEMANTICL.optim.weight_decay,
        )
        total_steps = (
            int(self.cfg.SEMANTICL.optim.max_epoch) * len(train_loader)
        )
        warmup_steps = (
            int(self.cfg.SEMANTICL.optim.warmup_epoch) * len(train_loader)
        )
        scheduler = build_cosine_scheduler(
            optimizer,
            lr=self.cfg.SEMANTICL.optim.lr,
            total_step=total_steps,
            lr_warmup_step=warmup_steps,
        )
        return optimizer, scheduler

    def train_one_task(self, task_id, datasets, metric_logger):
        self.vision_adapters.freeze_all_except_task(task_id)
        self.text_adapters.freeze_all_except_task(task_id)
        log_trainable_params(self.model, self.cfg)

        train_loader = self.get_dataloader(
            datasets["train"], task_id, is_train=True
        )
        self._fit_gaussian(train_loader, task_id)
        optimizer, scheduler = self._build_optimizer(train_loader)

        self.best_epoch = -1
        self.best_acc = -1.0
        global_step = 0
        max_epoch = int(self.cfg.SEMANTICL.optim.max_epoch)

        for epoch in tqdm(range(max_epoch), desc=f"task {task_id}"):
            self.model.train()
            classification_total = 0.0
            alignment_total = 0.0
            loss_total = 0.0
            batch_count = 0

            for batch_index, sample in enumerate(train_loader):
                if self.cfg.debug_flag and batch_index >= 2:
                    break
                scheduler.step(global_step)
                global_step += 1

                images, targets, task_ids = parse_sample(
                    sample,
                    is_train=True,
                    task_id=task_id,
                    cfg=self.cfg,
                )
                images = images.to(self.device)
                targets = targets.to(self.device)

                result = self.model.forward_train(images, task_id)
                classification_loss = F.cross_entropy(
                    result["outputs"], targets
                )
                alignment_loss = result["alignment_loss"]
                loss = (
                    classification_loss
                    + self.cfg.SEMANTICL.alignment_weight * alignment_loss
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [
                        parameter
                        for parameter in self.model.parameters()
                        if parameter.requires_grad
                    ],
                    max_norm=1.0,
                )
                optimizer.step()

                classification_total += classification_loss.item()
                alignment_total += alignment_loss.item()
                loss_total += loss.item()
                batch_count += 1
                metric_logger.add(
                    [
                        result["outputs"].detach().cpu().argmax(dim=1),
                        targets.cpu(),
                        task_ids,
                    ],
                    subset="train",
                )

            self._write_log(
                f"task={task_id} epoch={epoch} "
                f"classification_loss={classification_total / batch_count:.5f} "
                f"alignment_loss={alignment_total / batch_count:.5f} "
                f"total_loss={loss_total / batch_count:.5f}"
            )
            metric_logger.end_epoch()

            if datasets["val"] is not None:
                validation_accuracy = self.validate(
                    datasets["val"], task_id
                )
                if validation_accuracy > self.best_acc:
                    self.best_acc = validation_accuracy
                    self.best_epoch = epoch
                    self.save_model(task_id)

        if datasets["val"] is None:
            self.save_model(task_id)
        else:
            self.load_model(task_id=task_id)
            self._write_log(
                f"Restored validation-best epoch {self.best_epoch} "
                f"(accuracy={self.best_acc:.4f})."
            )

    @torch.no_grad()
    def validate(self, validation_datasets, task_id):
        self.model.eval()
        loader = self.get_dataloader(
            validation_datasets, task_id, is_train=False
        )
        correct = 0
        total = 0
        for batch_index, sample in enumerate(loader):
            if self.cfg.debug_flag and batch_index >= 2:
                break
            images, targets, _ = parse_sample(
                sample,
                is_train=False,
                task_id=task_id,
                cfg=self.cfg,
            )
            images = images.to(self.device)
            targets = targets.to(self.device)
            result = self.model.forward_train(images, task_id)
            correct += (
                result["outputs"].argmax(dim=1) == targets
            ).sum().item()
            total += targets.numel()
        return correct / max(total, 1)

    @torch.no_grad()
    def evaluate_all(
        self,
        datasets,
        metric_logger,
        metric_writer,
        accuracy_history,
    ):
        self.model.eval()
        for task_id in tqdm(
            range(self.cfg.nb_task), desc="evaluation", leave=False
        ):
            loader = self.get_dataloader(
                datasets["test"], task_id, is_train=False
            )
            for batch_index, sample in enumerate(loader):
                if self.cfg.debug_flag and batch_index >= 2:
                    break
                images, targets, task_ids = parse_sample(
                    sample,
                    is_train=False,
                    task_id=task_id,
                    cfg=self.cfg,
                )
                images = images.to(self.device)
                targets = targets.to(self.device)
                result = self.model.forward_eval(images, task_id)
                metric_logger.add(
                    [
                        result["outputs"].cpu().argmax(dim=1),
                        targets.cpu(),
                        task_ids,
                    ],
                    subset="test",
                )

        per_task_accuracy = metric_logger.accuracy_per_task
        accuracy_history.append(per_task_accuracy)
        record = {
            "acc_per_task": [
                round(100 * accuracy, 2)
                for accuracy in per_task_accuracy
            ]
        }
        metric_writer.write(json.dumps(record) + "\n")
        metric_writer.flush()
        print(record)
        metric_logger.end_task()

    def train_and_eval(self, datasets):
        accuracy_history = []
        metric_logger = Logger(list_subsets=["train", "test"])
        metrics_path = Path(self.cfg.log_path, "metrics.json")

        with metrics_path.open("w", encoding="utf-8") as metric_writer:
            if self.cfg.eval_only:
                if int(self.model.task_learnt.item()) < 1:
                    raise RuntimeError(
                        "The checkpoint contains no learned task."
                    )
                self.evaluate_all(
                    datasets,
                    metric_logger,
                    metric_writer,
                    accuracy_history,
                )
                return

            for task_id in range(self.cfg.nb_task):
                torch.cuda.empty_cache()
                self._write_log(f"Training task {task_id}: {self.task_names[task_id]}")
                self.train_one_task(task_id, datasets, metric_logger)
                self._write_log(f"Evaluating after task {task_id}")
                self.evaluate_all(
                    datasets,
                    metric_logger,
                    metric_writer,
                    accuracy_history,
                )
                torch.cuda.empty_cache()

            results = cal_MTIL_metrics(accuracy_history)
            for key in ("transfer", "avg", "last", "results_mean"):
                metric_writer.write(json.dumps(results[key]) + "\n")
            metric_writer.flush()
