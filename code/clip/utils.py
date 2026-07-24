# -*- coding: utf-8 -*-
# @Time    : 8/17/25
# @Author  : Daniel Peng
# @Affiliation  : Institute of Automation，Chinese Academy of Sciences
# @Email   : pengjie2023@ia.ac.cn
import torch
import torch.nn.functional as F
import os
import json
import torch


def apply_bw(x: torch.Tensor, out: torch.Tensor, bw: torch.Tensor):
    """
    x:   [N, B*P, D] 或 [B*P, N, D]
    out: 与 x 同形状
    bw:  [B] 或标量（None/0-dim），仅按 batch 维缩放
    """
    if bw is None:
        return out

    bw = bw.to(device=x.device, dtype=x.dtype)

    if bw.dim() == 0:
        bw = bw.unsqueeze(0)

    # 自动匹配 batch 维
    if bw.numel() == x.shape[1]:  # 没扩展 prompt
        bw = bw.view(1, x.shape[1], 1)
    elif bw.numel() == x.shape[0]:
        bw = bw.view(x.shape[0], 1, 1)
    elif bw.numel() * (x.shape[1] // bw.numel()) == x.shape[1]:  # 考虑 prompt 扩展
        P = x.shape[1] // bw.numel()
        bw = bw.repeat_interleave(P).view(1, x.shape[1], 1)
    else:
        raise RuntimeError(
            f"batch_weight length {bw.numel()} doesn't match batch dim of x {x.shape[:2]}"
        )

    return out * bw

def pool_features(
    x: torch.Tensor, 
    K: int, Lp: int, 
    pooling_type: str = "cls", 
    prepend: bool = False,
    has_prompt: bool = True,
) -> torch.Tensor:
    """
    Pool features after prompt concatenation.

    Args:
        x (torch.Tensor): Input tensor of shape [B*P, L+K*Lp, D] 
                          (or [B, L, D] if has_prompt=False).
        K (int): Number of prompt groups per partition.
        Lp (int): Length of each prompt group.
        pooling_type (str): "cls", "prompt", or "fusion".
        prepend (bool): Whether prompts are prepended.
        has_prompt (bool): Whether prompts were added (prom_seq is not None).

    Returns:
        torch.Tensor: Pooled feature of shape [B*P, D].
    """
    if pooling_type == "cls":
        if not has_prompt:
            feat = x[:, 0, :]  # 没有 prompt，CLS 永远在第一个位置
        else:
            if prepend:
                feat = x[:, K*Lp, :]   # CLS 被推到 prompt 后面
            else:
                feat = x[:, 0, :]      # CLS 还是第 0 个
    elif pooling_type == "prompt":
        if not has_prompt:
            raise ValueError("Prompt pooling requested but no prompts were added.")
        if prepend:
            feat = x[:, :K*Lp, :].mean(dim=1)  # prompts 在前面
        else:
            feat = x[:, -K*Lp:, :].mean(dim=1) # prompts 在后面
    elif pooling_type == "fusion":
        if not has_prompt:
            feat = x[:, 0, :]  # 没 prompt 就退化为 cls pooling
        else:
            if prepend:
                cls_feat = x[:, K*Lp, :]
                prompt_feat = x[:, :K*Lp, :].mean(dim=1)
            else:
                cls_feat = x[:, 0, :]
                prompt_feat = x[:, -K*Lp:, :].mean(dim=1)
            feat = cls_feat + prompt_feat
    else:
        raise ValueError(f"Invalid pooling_type: {pooling_type}")

    return feat

def compute_prompt_weights(sim_sel: torch.Tensor, 
                           method: str = "softmax", 
                           tau: float = 1.0, 
                           threshold: float = 0.0) -> torch.Tensor:
    """
    计算 prompt 权重，用于 query-key 相似度调制 value。

    参数:
        sim_sel: torch.Tensor, 相似度向量 [num_prompts]
        method: str, 权重计算方法
            - "softmax": 使用 softmax 分布化（适合注意力分配）
            - "sigmoid": 使用 sigmoid 独立映射到 [0,1]
            - "raw": 使用非负化的原始相似度（可配合 threshold）
        tau: float, softmax 温度参数（越小分布越尖锐）
        threshold: float, 阈值（仅在 raw 模式下有效，用于稀疏化）

    返回:
        weights: torch.Tensor, prompt 权重 [num_prompts]
    """

    if method == "softmax":
        weights = F.softmax(sim_sel / tau, dim=-1)

    elif method == "sigmoid":
        weights = torch.sigmoid(sim_sel)

    elif method == "raw":
        weights = torch.relu(sim_sel)  # 负相似度置零
        if threshold > 0.0:
            weights = torch.where(weights < threshold, torch.zeros_like(weights), weights)
        # 避免全 0 的情况，归一化可选
        # if weights.sum() > 0:
        #     weights = weights / (weights.sum() + 1e-6)

    else:
        raise ValueError(f"Unknown method: {method}. Choose from ['softmax', 'sigmoid', 'raw'].")

    return weights

def modulate_prompts(prom_seq_raw: torch.Tensor,
                     sim_weight: torch.Tensor,
                     Lp: int,
                     apply_modulation: bool = True) -> torch.Tensor:
    """
    根据 sim_weight 调制 prompt 表示

    Args:
        prom_seq_raw: [B, P*K*Lp, D] 原始 prompt 序列
        sim_weight:   [B, P, K] 相似度权重
        Lp: 每个 prompt 的长度
        apply_modulation: 是否应用调制 (True=调制, False=不调制)

    Returns:
        prom_seq: [B, P*K*Lp, D] 调制后的 prompt 序列
    """
    B, P, K = sim_weight.shape
    D = prom_seq_raw.size(-1)

    if apply_modulation:
        # 扩展权重到 token 维度
        sim_weight_exp = (
            sim_weight.unsqueeze(-1)     # [B, P, K, 1]
                     .unsqueeze(-1)     # [B, P, K, 1, 1]
                     .expand(B, P, K, Lp, D)  # [B, P, K, Lp, D]
        )
        # 调制每个 token
        prom_seq_raw = prom_seq_raw.view(B, P, K, Lp, D) * sim_weight_exp

    # reshape 回到 [B, P*K*Lp, D]
    prom_seq = prom_seq_raw.view(B, P * K * Lp, D)
    return prom_seq

def log_sim_weight(sim_weight: torch.Tensor, train_task_id: int, test_task_id: int, log_path: str):
    """
    记录 sim_weight 的池子平均值，保存为 json
    每个 train_task_id-test_task_id 对应一个列表，记录多个 batch 的结果

    Args:
        sim_weight: [B, P, K] 相似度权重
        train_task_id: 训练任务 id
        test_task_id: 测试任务 id
        log_path: 保存路径 (json 文件)
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # [B, P, K] -> [P]
    sim_pool_mean = sim_weight.mean(dim=(0, 2)).detach().cpu().tolist()

    # 键名
    key = f"{train_task_id}-{test_task_id}"

    # 如果文件存在，先读
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            log_data = json.load(f)
    else:
        log_data = {}

    # 如果 key 不存在，初始化为空列表
    if key not in log_data:
        log_data[key] = []

    # append 当前的平均值
    log_data[key].append(sim_pool_mean)

    # 保存
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=4)