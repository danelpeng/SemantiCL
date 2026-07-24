# SemantiCL code

This directory reproduces the **ICME 2026 Oral** conference subset of
*SemantiCL: Unlocking Semantic Knowledge Transfer for Multimodal Continual
Learning*.

It contains the entry point, trainer, CPM implementation, configurations,
adapted CLIP backbone, MTIL data loaders, and conceptual-description files
needed to reproduce the method.

## Method scope

This implementation contains:

- conceptual prompts generated from fine-grained class descriptions;
- task-specific adapters in all CLIP ViT-B/16 Transformer layers;
- Conceptual Prototype Memory top-K routing (`K=5`);
- historical-adapter reuse based on conceptual similarity;
- classification loss plus prototype alignment loss (`alpha=0.1`); and
- Gaussian task routing at inference.

This implementation does not use a visual prompt pool or a clustered
prototype-contrastive path.

## Installation

Run installation from the repository root:

```bash
bash code/setup_environment.sh 11.8
conda activate semanticl
```

Prepare MTIL under `datasets/MTIL` as described in
[`code/datasets.md`](datasets.md). Conceptual descriptions required by the
paper are already included under `code/descriptions/gpt-4o/v2`.

## Verify data and configuration

From the repository root:

```bash
python code/main.py \
  --config-path code/configs/MTIL.yaml \
  --gpu-id 0 \
  --check
```

This validates CUDA, the selected datasets, and every required description
file without loading CLIP.

## Smoke test

The following command trains and evaluates two batches of the first task:

```bash
python code/main.py \
  --config-path code/configs/MTIL.yaml \
  --gpu-id 0 \
  --debug \
  train_one_dataset 0 \
  num_workers 0 \
  SEMANTICL.optim.batch_size 16 \
  SEMANTICL.optim.max_epoch 1
```

`--debug` verifies the pipeline only; its accuracy is not meaningful.

## Reproduce the paper protocols

```bash
# MTIL Order-I
python code/main.py \
  --config-path code/configs/MTIL.yaml \
  --gpu-id 0

# MTIL Order-II
python code/main.py \
  --config-path code/configs/MTIL-order-II.yaml \
  --gpu-id 0

# MTIL 16-shot
python code/main.py \
  --config-path code/configs/MTIL-FS.yaml \
  --gpu-id 0
```

The paper settings use CLIP ViT-B/16, batch size 128, learning rate 0.1,
10 epochs per task, `K=5`, and alignment weight `0.1`. Values can be overridden
after the named arguments using YACS key-value pairs. Conceptual prompts are
encoded in memory-bounded chunks with activation checkpointing; adjust
`SEMANTICL.text_chunk_size` only when adapting the code to a different GPU.

## Evaluation-only

```bash
python code/main.py \
  --config-path code/configs/MTIL.yaml \
  --gpu-id 0 \
  eval_only True \
  load_file /path/to/experiments/.../ckpt/task_10.pt
```

Use the same protocol and task order as the checkpoint. Conference-version
checkpoints use a dedicated format and are not interchangeable with other
SemantiCL implementations.

## Outputs

Runs are saved under:

```text
experiments/<timestamp>/<scenario>/<benchmark>/
├── config.yaml
├── output.txt
├── metrics.json
└── ckpt/
```

## Tests

```bash
python -m unittest discover -s code/tests -v
```

## Directory structure

```text
code/
├── clip/                 # adapted CLIP backbone
├── configs/
│   ├── MTIL.yaml
│   ├── MTIL-order-II.yaml
│   └── MTIL-FS.yaml
├── descriptions/         # conceptual prompts used by the paper
├── semanticl/            # MTIL datasets and shared utilities
├── config.py
├── datasets.md
├── model.py
├── requirements.txt
├── setup_environment.sh
├── trainer.py
├── tests/
└── main.py
```
