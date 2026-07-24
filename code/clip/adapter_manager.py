# -*- coding: utf-8 -*-
# @Time    : 8/17/25
# @Author  : Daniel Peng
# @Affiliation  : Institute of Automation，Chinese Academy of Sciences
# @Email   : pengjie2023@ia.ac.cn


import torch.nn as nn
from .adapter import Adapter

class AdapterManager(nn.Module):
    def __init__(self, num_layers, d_model, num_tasks=1, bottleneck=64, init_type="adapter",
                 init_layers=None, dropout=0.0, adapter_scalar=0.1, layernorm_option="in"):
        """
        Args:
            num_layers: Transformer 总层数
            d_model: 隐藏维度
            num_tasks: 任务数量，每个任务有独立一组 Adapter
            bottleneck: 降维大小
            init_type: "adapter" 或 "lora"
            init_layers: list, 指定在哪些层启用 adapter（例：[3,6,9]）
        """
        super().__init__()
        self.num_layers = num_layers
        self.num_tasks = num_tasks
        self.init_layers = set(init_layers) if init_layers is not None else set(range(num_layers))

        self.adapters = nn.ModuleDict()
        for task_id in range(num_tasks):
            for layer_id in range(num_layers):
                if layer_id in self.init_layers:
                    key = f"task{task_id}_layer{layer_id}"
                    self.adapters[key] = Adapter(
                        d_model=d_model,
                        bottleneck=bottleneck,
                        dropout=dropout,
                        init_option=init_type,
                        adapter_scalar=adapter_scalar,
                        adapter_layernorm_option=layernorm_option,
                    )

    def get(self, layer_id, task_id=0):
        """获取指定 task 的某层 Adapter"""
        key = f"task{task_id}_layer{layer_id}"
        try:
            return self.adapters[key]
        except KeyError:
            return None

    def freeze_all(self):
        """冻结所有 Adapter"""
        for adapter in self.adapters.values():
            for p in adapter.parameters():
                p.requires_grad = False

    def freeze_all_except_task(self, task_id):
        """冻结除当前 task 外的所有 Adapter"""
        for key, adapter in self.adapters.items():
            requires_grad = f"task{task_id}_" in key
            for p in adapter.parameters():
                p.requires_grad = requires_grad

    def unfreeze_layers_for_task(self, layer_ids, task_id):
        """只解冻当前 task 的指定层"""
        for i in layer_ids:
            key = f"task{task_id}_layer{i}"
            if key in self.adapters:
                for p in self.adapters[key].parameters():
                    p.requires_grad = True