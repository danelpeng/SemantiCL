# SemantiCL: Unlocking Semantic Knowledge Transfer for Multimodal Continual Learning

Conference version accepted as an **Oral Paper at IEEE ICME 2026**.

**Authors:** Jie Peng*, Kunpeng Wang*, Changde Du, Yizhuo Lu, Kaijun Zhang,
and Huiguang He.

- [Code and reproduction instructions](code/README.md)

<p align="center">
  <img src="assets/motivation.png" alt="Motivation: human semantic memory" width="720">
</p>

## Overview

The ICME conference version studies semantic knowledge transfer through:

1. LLM-generated conceptual prompts that enrich CLIP's text space;
2. task-specific conceptual adapters in the image and text encoders;
3. a Conceptual Prototype Memory (CPM) that retrieves semantically related
   historical adapters; and
4. a prototype alignment objective that connects adapted image features with
   text-aligned concepts.

<p align="center">
  <img src="assets/method.png" alt="SemantiCL method overview" width="1000">
</p>

The self-contained implementation and paper configurations are available under
[`code/`](code/).

## Citation

```bibtex
@inproceedings{peng2026semanticl,
  title     = {SemantiCL: Unlocking Semantic Knowledge Transfer for Multimodal Continual Learning},
  author    = {Peng, Jie and Wang, Kunpeng and Du, Changde and Lu, Yizhuo and Zhang, Kaijun and He, Huiguang},
  booktitle = {2026 IEEE International Conference on Multimedia and Expo (ICME)},
  year      = {2026}
}
```

The entry will be updated if the final proceedings metadata differs.
