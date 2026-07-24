import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions.multivariate_normal import MultivariateNormal
from torch.utils.checkpoint import checkpoint

from clip import clip
from clip.adapter_manager import AdapterManager


def _normalize(features):
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class RoutedAdapterManager(AdapterManager):
    """Adapter pool with the CPM routing rule from the conference paper.

    The primary adapter belongs to the current (or inferred) task. During
    training, CPM can additionally select one frozen historical adapter and
    weight its residual output by semantic similarity.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.secondary_task_id = None
        self.secondary_weight = None

    def set_secondary_route(self, task_id=None, weight=None):
        self.secondary_task_id = None if task_id is None else int(task_id)
        self.secondary_weight = weight

    def clear_secondary_route(self):
        self.secondary_task_id = None
        self.secondary_weight = None

    @staticmethod
    def _broadcast_weight(weight, output):
        if weight is None:
            return 1.0
        weight = torch.as_tensor(
            weight, device=output.device, dtype=output.dtype
        )
        if weight.numel() == 1:
            return weight.reshape(1, 1, 1)
        if weight.numel() == output.shape[1]:
            return weight.reshape(1, output.shape[1], 1)
        if weight.numel() == output.shape[0]:
            return weight.reshape(output.shape[0], 1, 1)
        raise RuntimeError(
            "CPM route weight does not match the adapter batch dimension: "
            f"weight={weight.numel()}, output={tuple(output.shape)}"
        )

    def get(self, layer_id, task_id=0):
        primary_key = f"task{int(task_id)}_layer{layer_id}"
        if primary_key not in self.adapters:
            return None
        primary = self.adapters[primary_key]

        if self.secondary_task_id is None:
            return primary

        secondary_key = f"task{self.secondary_task_id}_layer{layer_id}"
        if secondary_key not in self.adapters:
            return primary
        secondary = self.adapters[secondary_key]
        secondary_weight = self.secondary_weight

        def routed_adapter(hidden_states):
            primary_output = primary(hidden_states)
            secondary_output = secondary(hidden_states)
            weight = self._broadcast_weight(secondary_weight, secondary_output)
            return primary_output + weight * secondary_output

        return routed_adapter


class ConceptualPromptBank:
    """Tokenized LLM descriptions grouped by task and class."""

    def __init__(self, task_names, class_names, description_dir):
        self.task_names = list(task_names)
        self._tokens = {}
        self._counts = {}
        self._prompts = {}
        description_dir = Path(description_dir)

        for task_id, (task_name, task_classes) in enumerate(
            zip(self.task_names, class_names)
        ):
            path = description_dir / f"{task_name}.json"
            with path.open("r", encoding="utf-8") as handle:
                descriptions = json.load(handle)

            prompts = []
            counts = []
            for class_name in task_classes:
                class_descriptions = descriptions.get(class_name, [])
                if not class_descriptions:
                    class_descriptions = [f"a photo of a {class_name}"]
                clean_name = class_name.replace("_", " ")
                class_prompts = [
                    f"{clean_name} which is {str(description).rstrip('.')}."
                    for description in class_descriptions
                ]
                prompts.extend(class_prompts)
                counts.append(len(class_prompts))

            self._prompts[task_id] = prompts
            self._counts[task_id] = counts
            self._tokens[task_id] = clip.tokenize(prompts, truncate=True)

    def tokens(self, task_id, device):
        return self._tokens[int(task_id)].to(device)

    def class_prompt_counts(self, task_id):
        return self._counts[int(task_id)]

    def prompts(self, task_id):
        return self._prompts[int(task_id)]


class ConceptualPrototypeMemory:
    """Frozen CLIP text prototypes used for routing and alignment."""

    def __init__(self, prototypes):
        self.prototypes = {
            int(task_id): tensor.detach().float().cpu()
            for task_id, tensor in prototypes.items()
        }

    @classmethod
    @torch.no_grad()
    def build(cls, prompt_bank, original_clip, device, batch_size=256):
        prototypes = {}
        original_clip.eval()
        for task_id in range(len(prompt_bank.task_names)):
            tokens = prompt_bank.tokens(task_id, device)
            task_features = []
            for start in range(0, tokens.shape[0], batch_size):
                features = original_clip.encode_text(tokens[start:start + batch_size])
                task_features.append(_normalize(features).float().cpu())
            prototypes[task_id] = torch.cat(task_features, dim=0)
        return cls(prototypes)

    def get(self, task_id, device):
        return self.prototypes[int(task_id)].to(device)

    @torch.no_grad()
    def select_history(self, query_features, current_task_id, top_k):
        """Select one historical task using Eq. (6), batchwise."""
        if current_task_id <= 0:
            return None, None

        per_task_scores = []
        for task_id in range(current_task_id):
            prototypes = self.get(task_id, query_features.device)
            similarity = query_features.float() @ prototypes.t()
            k = min(int(top_k), prototypes.shape[0])
            per_task_scores.append(similarity.topk(k=k, dim=1).values.mean(dim=1))

        scores = torch.stack(per_task_scores, dim=1)
        selected_task = int(scores.mean(dim=0).argmax().item())
        selected_weight = scores[:, selected_task]
        return selected_task, selected_weight

    def alignment_loss(self, image_features, task_id, top_k):
        """Align adapted image queries with current-task prototypes (Eq. 8)."""
        prototypes = self.get(task_id, image_features.device)
        similarity = image_features.float() @ prototypes.t()
        k = min(int(top_k), prototypes.shape[0])
        return 1.0 - similarity.topk(k=k, dim=1).values.mean()


def load_clip_models(cfg, num_tasks):
    backbone_name = cfg.model_backbone_name
    model_path = clip._download(clip._MODELS[backbone_name])
    try:
        archive = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = archive.state_dict()
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    vision_adapters = RoutedAdapterManager(
        num_layers=12,
        d_model=768,
        num_tasks=num_tasks,
        bottleneck=cfg.SEMANTICL.adapter_bottleneck,
        adapter_scalar=cfg.SEMANTICL.adapter_scalar,
        init_layers=list(range(12)),
    )
    text_adapters = RoutedAdapterManager(
        num_layers=12,
        d_model=512,
        num_tasks=num_tasks,
        bottleneck=cfg.SEMANTICL.adapter_bottleneck,
        adapter_scalar=cfg.SEMANTICL.adapter_scalar,
        init_layers=list(range(12)),
    )
    design_details = {
        "vision_depth": 0,
        "language_depth": 0,
        "vision_ctx": 0,
        "language_ctx": 0,
        "pool_size": num_tasks,
    }

    adapted_clip = clip.build_model(
        dict(state_dict),
        design_details,
        vision_adapter_manager=vision_adapters,
        text_adapter_manager=text_adapters,
    )
    original_clip = clip.build_model(dict(state_dict), design_details)
    return adapted_clip, original_clip, vision_adapters, text_adapters


class SemantiCLModel(nn.Module):
    def __init__(
        self,
        cfg,
        adapted_clip,
        original_clip,
        vision_adapters,
        text_adapters,
        prompt_bank,
        prototype_memory,
    ):
        super().__init__()
        self.cfg = cfg
        self.clip_model = adapted_clip
        self.original_clip = original_clip
        self.vision_adapters = vision_adapters
        self.text_adapters = text_adapters
        self.prompt_bank = prompt_bank
        self.prototype_memory = prototype_memory
        self.num_tasks = len(prompt_bank.task_names)
        self.feature_dim = adapted_clip.visual.output_dim

        self.register_buffer(
            "means", torch.zeros(self.num_tasks, self.feature_dim, dtype=torch.float)
        )
        self.register_buffer(
            "covars",
            torch.zeros(
                self.num_tasks,
                self.feature_dim,
                self.feature_dim,
                dtype=torch.float,
            ),
        )
        self.register_buffer("task_learnt", torch.tensor(0, dtype=torch.long))

    def train(self, mode=True):
        super().train(mode)
        self.original_clip.eval()
        return self

    @torch.no_grad()
    def encode_query(self, images):
        return _normalize(self.original_clip.encode_image(images)).float()

    def encode_image(
        self,
        images,
        primary_task_id,
        secondary_task_id=None,
        secondary_weight=None,
        adapter_weight=None,
    ):
        self.vision_adapters.set_secondary_route(
            secondary_task_id, secondary_weight
        )
        output = self.clip_model.visual(
            images.type(self.clip_model.dtype),
            prompt_ids=None,
            batch_weight=adapter_weight,
            cur_train_task_id=int(primary_task_id),
            domain_pred_task_id=-1,
        )
        self.vision_adapters.clear_secondary_route()
        features = output[0] if isinstance(output, tuple) else output
        return _normalize(features)

    def _encode_text_chunk(
        self,
        tokens,
        primary_task_id,
        secondary_task_id=None,
        secondary_weight=None,
        adapter_weight=None,
    ):
        self.text_adapters.set_secondary_route(
            secondary_task_id, secondary_weight
        )
        x = self.clip_model.token_embedding(tokens).type(self.clip_model.dtype)
        x = x + self.clip_model.positional_embedding.type(self.clip_model.dtype)
        x = x.permute(1, 0, 2)
        x, _ = self.clip_model.transformer(
            x,
            prompt_ids=None,
            batch_weight=adapter_weight,
            cur_train_task_id=int(primary_task_id),
            domain_pred_task_id=-1,
        )
        x = x.permute(1, 0, 2)
        x = self.clip_model.ln_final(x).type(self.clip_model.dtype)
        rows = torch.arange(x.shape[0], device=x.device)
        features = x[rows, tokens.argmax(dim=-1)] @ self.clip_model.text_projection
        self.text_adapters.clear_secondary_route()
        return _normalize(features)

    def encode_text(
        self,
        tokens,
        primary_task_id,
        secondary_task_id=None,
        secondary_weight=None,
        adapter_weight=None,
    ):
        """Encode conceptual prompts in memory-bounded chunks.

        Checkpointing is applied only while training. It recomputes the text
        Transformer during backward without changing the paper objective.
        """
        chunk_size = int(self.cfg.SEMANTICL.text_chunk_size)
        encoded_chunks = []
        trainable_anchor = next(
            (
                parameter.reshape(-1)[0]
                for parameter in self.text_adapters.parameters()
                if parameter.requires_grad
            ),
            None,
        )

        for start in range(0, tokens.shape[0], chunk_size):
            token_chunk = tokens[start:start + chunk_size]
            if (
                self.training
                and torch.is_grad_enabled()
                and trainable_anchor is not None
            ):
                def encode_with_anchor(chunk, anchor):
                    features = self._encode_text_chunk(
                        chunk,
                        primary_task_id=primary_task_id,
                        secondary_task_id=secondary_task_id,
                        secondary_weight=secondary_weight,
                        adapter_weight=adapter_weight,
                    )
                    return features + anchor.to(features.dtype) * 0.0

                features = checkpoint(
                    encode_with_anchor,
                    token_chunk,
                    trainable_anchor,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                features = self._encode_text_chunk(
                    token_chunk,
                    primary_task_id=primary_task_id,
                    secondary_task_id=secondary_task_id,
                    secondary_weight=secondary_weight,
                    adapter_weight=adapter_weight,
                )
            encoded_chunks.append(features)
        return torch.cat(encoded_chunks, dim=0)

    @staticmethod
    def _average_prompt_logits(prompt_logits, counts):
        class_logits = []
        start = 0
        for count in counts:
            class_logits.append(
                prompt_logits[:, start:start + count].mean(dim=1)
            )
            start += count
        return torch.stack(class_logits, dim=1)

    def _classification_logits(self, image_features, text_features, task_id):
        prompt_logits = (
            self.clip_model.logit_scale.exp()
            * image_features
            @ text_features.t()
        )
        return self._average_prompt_logits(
            prompt_logits,
            self.prompt_bank.class_prompt_counts(task_id),
        )

    def forward_train(self, images, task_id):
        query_features = self.encode_query(images)
        history_task, history_weight = self.prototype_memory.select_history(
            query_features,
            current_task_id=int(task_id),
            top_k=self.cfg.SEMANTICL.top_k,
        )
        text_history_weight = (
            None if history_weight is None else history_weight.mean()
        )

        image_features = self.encode_image(
            images,
            primary_task_id=task_id,
            secondary_task_id=history_task,
            secondary_weight=history_weight,
        )
        tokens = self.prompt_bank.tokens(task_id, images.device)
        text_features = self.encode_text(
            tokens,
            primary_task_id=task_id,
            secondary_task_id=history_task,
            secondary_weight=text_history_weight,
        )
        logits = self._classification_logits(
            image_features, text_features, task_id
        )
        alignment_loss = self.prototype_memory.alignment_loss(
            image_features,
            task_id=task_id,
            top_k=self.cfg.SEMANTICL.top_k,
        )
        return {
            "outputs": logits,
            "alignment_loss": alignment_loss,
            "history_task": history_task,
        }

    @torch.no_grad()
    def route_by_gaussian(self, query_features):
        learned = int(self.task_learnt.item())
        if learned < 1:
            raise RuntimeError("No learned adapter is available for inference.")
        if learned == 1:
            weights = torch.ones(
                query_features.shape[0],
                device=query_features.device,
                dtype=query_features.dtype,
            )
            return 0, weights

        distributions = [
            MultivariateNormal(self.means[index], self.covars[index])
            for index in range(learned)
        ]
        log_probs = torch.stack(
            [distribution.log_prob(query_features.float()) for distribution in distributions],
            dim=1,
        )
        sample_routes = log_probs.argmax(dim=1)
        if self.cfg.SEMANTICL.batchwise_routing:
            route_task = int(torch.mode(sample_routes).values.item())
        else:
            route_task = int(sample_routes[0].item())
        selected_log_prob = log_probs[:, route_task]
        adapter_weight = torch.sigmoid(
            selected_log_prob / query_features.shape[1] - 1.0
        )
        return route_task, adapter_weight

    @torch.no_grad()
    def forward_eval(self, images, class_task_id):
        query_features = self.encode_query(images)
        route_task, adapter_weight = self.route_by_gaussian(query_features)
        image_features = self.encode_image(
            images,
            primary_task_id=route_task,
            adapter_weight=adapter_weight,
        )
        tokens = self.prompt_bank.tokens(class_task_id, images.device)
        text_features = self.encode_text(
            tokens,
            primary_task_id=route_task,
            adapter_weight=adapter_weight.mean(),
        )
        logits = self._classification_logits(
            image_features, text_features, class_task_id
        )
        return {
            "outputs": logits,
            "route_task": route_task,
            "adapter_weight": adapter_weight,
        }
