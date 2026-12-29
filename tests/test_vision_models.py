import unittest

try:
    import torch
except ImportError:
    torch = None

FAMILIES = ("vgg", "resnet", "resnext", "inception")
WIDTHS = (16, 32, 64)

# Число параметров при C=16, 32, 64 (conv без bias, BN affine, Linear с bias).
EXPECTED_PARAMETERS = {
    16: {"vgg": 9690, "resnet": 9690, "resnext": 2778, "inception": 2042},
    32: {"vgg": 37802, "resnet": 37802, "resnext": 10154, "inception": 7274},
    64: {"vgg": 149322, "resnet": 149322, "resnext": 38730, "inception": 27338},
}


def make_net(family, width):
    from backend.vision_models import VisionNet

    return VisionNet(family, width)


def vgg_copy_of_resnet(resnet):
    # Строим VGG с теми же весами conv/BN, чтобы отличить эффект skip-связи.
    plain = make_net("vgg", resnet.width).eval()
    block_map = {
        "conv1.weight": "net.0.weight",
        "bn1.weight": "net.1.weight",
        "bn1.bias": "net.1.bias",
        "bn1.running_mean": "net.1.running_mean",
        "bn1.running_var": "net.1.running_var",
        "bn1.num_batches_tracked": "net.1.num_batches_tracked",
        "conv2.weight": "net.3.weight",
        "bn2.weight": "net.4.weight",
        "bn2.bias": "net.4.bias",
        "bn2.running_mean": "net.4.running_mean",
        "bn2.running_var": "net.4.running_var",
        "bn2.num_batches_tracked": "net.4.num_batches_tracked",
    }
    state = {}
    for name, value in resnet.state_dict().items():
        if name.startswith("block"):
            prefix, tail = name.split(".", 1)
            name = prefix + "." + block_map[tail]
        state[name] = value
    plain.load_state_dict(state, strict=True)
    return plain


@unittest.skipIf(torch is None, "PyTorch не установлен (нужен .venv-nn)")
class VisionNetTests(unittest.TestCase):
    def test_logits_and_maps_shape(self):
        torch.manual_seed(0)
        for family in FAMILIES:
            for width in WIDTHS:
                with self.subTest(family=family, width=width):
                    model = make_net(family, width)
                    x = torch.randn(4, 784)
                    logits = model(x)
                    maps = model.features(x)
                    self.assertEqual(tuple(logits.shape), (4, 10))
                    self.assertEqual(tuple(maps.shape), (4, 8, 28, 28))
                    self.assertTrue(torch.isfinite(logits).all())
                    self.assertTrue(torch.isfinite(maps).all())

                    model.eval()
                    with torch.no_grad():
                        self.assertEqual(tuple(model(x[:1]).shape), (1, 10))
                        self.assertEqual(tuple(model.features(x[:1]).shape), (1, 8, 28, 28))

    def test_gradients_flow_to_input_and_all_parameters(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                torch.manual_seed(1)
                model = make_net(family, 16)
                x = torch.randn(8, 784, requires_grad=True)
                y = torch.arange(8) % 10
                loss = torch.nn.functional.cross_entropy(model(x), y)
                loss.backward()

                self.assertIsNotNone(x.grad)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(x.grad.abs().sum().item(), 0.0)
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(parameter.grad.abs().sum().item(), 0.0, name)

    def test_features_are_differentiable_and_use_only_stem(self):
        torch.manual_seed(2)
        model = make_net("resnet", 16)
        x = torch.randn(4, 784, requires_grad=True)
        maps = model.features(x)
        maps.sum().backward()

        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)
        for name, parameter in model.named_parameters():
            if name.startswith("stem."):
                self.assertIsNotNone(parameter.grad, name)
            else:
                self.assertIsNone(parameter.grad, name)

    def test_features_are_first_eight_relu_maps_of_stem(self):
        torch.manual_seed(3)
        x = torch.randn(5, 784)
        for family in FAMILIES:
            for width in WIDTHS:
                with self.subTest(family=family, width=width):
                    model = make_net(family, width).eval()
                    with torch.no_grad():
                        maps = model.features(x)
                        expected = model.stem(x)[:, :8]
                    torch.testing.assert_close(maps, expected)
                    self.assertEqual(tuple(maps.shape), (5, 8, 28, 28))
                    self.assertTrue((maps >= 0).all())  # ReLU не даёт отрицательных значений

    def test_resnet_skip_differs_from_vgg_with_same_weights(self):
        for width in WIDTHS:
            with self.subTest(width=width):
                torch.manual_seed(4)
                resnet = make_net("resnet", width).eval()
                plain = vgg_copy_of_resnet(resnet)
                x = torch.randn(6, 784)
                with torch.no_grad():
                    skip_logits = resnet(x)
                    plain_logits = plain(x)
                    # Stem одинаковый, значит различие вносит skip внутри блоков.
                    torch.testing.assert_close(resnet.features(x), plain.features(x))
                    self.assertFalse(torch.allclose(skip_logits, plain_logits))

                    # В ResNet ReLU стоит после суммы F(x) + x, а не до неё.
                    block = resnet.block1
                    h = resnet.stem(x)
                    residual = block.bn2(block.conv2(block.relu(block.bn1(block.conv1(h)))))
                    torch.testing.assert_close(block(h), block.relu(residual + h))

    def test_parameter_counts(self):
        for width in WIDTHS:
            for family in FAMILIES:
                with self.subTest(family=family, width=width):
                    model = make_net(family, width)
                    total = sum(parameter.numel() for parameter in model.parameters())
                    self.assertEqual(total, EXPECTED_PARAMETERS[width][family])

    def test_architecture_details(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                model = make_net(family, 16)
                convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
                bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
                linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
                self.assertTrue(convs)
                for conv in convs:
                    self.assertIsNone(conv.bias)
                    self.assertEqual(conv.stride, (1, 1))
                    self.assertEqual(conv.padding, (conv.kernel_size[0] // 2,) * 2)
                for bn in bns:
                    self.assertTrue(bn.affine)
                self.assertEqual(len(linears), 1)
                self.assertEqual((linears[0].in_features, linears[0].out_features), (16, 10))
                self.assertIsNotNone(linears[0].bias)

                if family == "resnext":
                    for block in (model.block1, model.block2):
                        self.assertEqual((block.conv1.groups, block.conv2.groups), (4, 4))
                if family == "resnet":
                    for block in (model.block1, model.block2):
                        self.assertEqual((block.conv1.groups, block.conv2.groups), (1, 1))

    def test_invalid_family_and_width(self):
        with self.assertRaises(ValueError):
            make_net("alexnet", 16)
        for width in (8, 24, 128):
            with self.subTest(width=width), self.assertRaises(ValueError):
                make_net("vgg", width)


if __name__ == "__main__":
    unittest.main()
