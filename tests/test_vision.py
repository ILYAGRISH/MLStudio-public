"""Сопоставление схем L08 с реальными операциями PyTorch."""
import unittest
from importlib.util import find_spec

from backend.vision import compare


@unittest.skipUnless(find_spec("torch"), "PyTorch в .venv-nn")
class DiagramTests(unittest.TestCase):
    def test_costs_and_shapes_of_exported_networks(self):
        import torch
        from torch import nn

        for width in (16, 32, 64):
            for item in compare(width):
                with self.subTest(width=width, family=item["family"]):
                    exported = {"print": lambda *args: None}
                    exec(item["code"], exported)
                    model = exported["model"]
                    stages = [model.stem, model.block1, model.pool, model.block2, model.head[0], model.head[2]]
                    costs, shapes = [], []

                    def count(layer, inputs, output):
                        # Каждый выходной элемент использует одно ядро своего канала.
                        costs.append(output.numel() * layer.weight[0].numel())

                    def record(layer, inputs, output):
                        shapes.append("×".join(map(str, output.shape[1:])))

                    for module in model.modules():
                        if isinstance(module, (nn.Conv2d, nn.Linear)):
                            module.register_forward_hook(count)
                    for stage in stages:
                        stage.register_forward_hook(record)
                    with torch.no_grad():
                        model(torch.rand(1, 784))
                    self.assertEqual(shapes, [l["shape"] for l in item["layers"]])
                    self.assertEqual(sum(costs), item["macs"])
                    self.assertEqual(sum(p.numel() for p in model.parameters()), item["params"])
