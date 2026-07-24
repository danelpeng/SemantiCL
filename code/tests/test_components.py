import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPOSITORY_ROOT / "code"
for path in (REPOSITORY_ROOT, CODE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import setup_cfg
from model import (
    ConceptualPromptBank,
    ConceptualPrototypeMemory,
    RoutedAdapterManager,
)
from semanticl.datasets import get_task_names


class RoutedAdapterTests(unittest.TestCase):
    def test_secondary_adapter_is_similarity_weighted(self):
        manager = RoutedAdapterManager(
            num_layers=1,
            d_model=4,
            num_tasks=2,
            bottleneck=2,
            adapter_scalar=1.0,
            init_layers=[0],
        )
        hidden = torch.randn(3, 2, 4)
        primary = manager.adapters["task1_layer0"]
        secondary = manager.adapters["task0_layer0"]
        weight = torch.tensor([0.25, 0.75])

        expected = primary(hidden) + weight.view(1, 2, 1) * secondary(hidden)
        manager.set_secondary_route(task_id=0, weight=weight)
        actual = manager.get(layer_id=0, task_id=1)(hidden)
        torch.testing.assert_close(actual, expected)


class PrototypeMemoryTests(unittest.TestCase):
    def test_top_k_history_selection_and_alignment(self):
        memory = ConceptualPrototypeMemory(
            {
                0: torch.tensor([[1.0, 0.0]]),
                1: torch.tensor([[0.0, 1.0]]),
            }
        )
        query = torch.tensor([[0.0, 1.0], [0.1, 0.9]])
        query = query / query.norm(dim=-1, keepdim=True)

        task_id, weight = memory.select_history(
            query, current_task_id=2, top_k=1
        )
        self.assertEqual(task_id, 1)
        self.assertEqual(tuple(weight.shape), (2,))

        loss = memory.alignment_loss(
            torch.tensor([[1.0, 0.0]]), task_id=0, top_k=1
        )
        self.assertAlmostEqual(loss.item(), 0.0, places=6)


class ConfigurationTests(unittest.TestCase):
    def _load(self, filename):
        args = SimpleNamespace(
            config_path=str(CODE_ROOT / "configs" / filename),
            gpu_id=0,
            debug=False,
            opts=[],
        )
        return setup_cfg(args)

    def test_paper_hyperparameters(self):
        cfg = self._load("MTIL.yaml")
        self.assertEqual(cfg.SEMANTICL.top_k, 5)
        self.assertEqual(cfg.SEMANTICL.alignment_weight, 0.1)
        self.assertEqual(cfg.SEMANTICL.optim.batch_size, 128)
        self.assertEqual(cfg.SEMANTICL.optim.max_epoch, 10)
        self.assertEqual(cfg.SEMANTICL.text_chunk_size, 128)

    def test_protocol_task_counts(self):
        self.assertEqual(len(get_task_names(self._load("MTIL.yaml"))), 11)
        self.assertEqual(
            len(get_task_names(self._load("MTIL-order-II.yaml"))), 11
        )
        self.assertEqual(len(get_task_names(self._load("MTIL-FS.yaml"))), 8)

    def test_conceptual_prompt_template(self):
        bank = ConceptualPromptBank(
            ["Aircraft"],
            [["707-320"]],
            CODE_ROOT / "descriptions" / "gpt-4o" / "v2",
        )
        prompts = bank.prompts(0)
        self.assertEqual(len(prompts), 5)
        self.assertTrue(all("707-320 which is " in prompt for prompt in prompts))


if __name__ == "__main__":
    unittest.main()
