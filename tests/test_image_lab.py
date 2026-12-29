import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

try:
    from PIL import Image
    from backend import image_data
except ImportError:
    Image = None

try:
    import torch
except ImportError:
    torch = None


def archive():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for label in ("круг", "ромб"):
            for i in range(10):
                img = Image.new("RGB", (20, 24), (i*20, 80, int(label=="круг")*200))
                f = io.BytesIO()
                img.save(f, format="PNG")
                z.writestr(f"examples/{label}/{i}.png", f.getvalue())
            z.writestr(f"examples/{label}/copy.png", f.getvalue())
    buf.seek(0)
    return buf


@unittest.skipIf(Image is None, "Нужен Pillow")
class PersonalData(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/"datasets"
        self.summary = image_data.create("Учебный", [("shapes.zip", archive())], self.root)

    def test_dedup_and_stratified_split(self):
        self.assertEqual(self.summary["classes"], ["круг","ромб"])
        self.assertEqual(self.summary["duplicates"], 2)
        self.assertEqual(self.summary["splits"], {"train":16, "validation":2, "test":2})
        manifest = image_data.manifest(self.summary["id"], self.root)
        self.assertEqual(len({r["sha256"] for r in manifest["files"]}), 20)
        for split in self.summary["splits"]:
            self.assertEqual({r["class_id"] for r in manifest["files"] if r["split"] == split}, {0,1})

    def test_reject_unsafe_and_broken_files_atomically(self):
        with self.assertRaises(ValueError):
            image_data.create("Набор", [("../outside.png", io.BytesIO())], self.root)
        with self.assertRaises(OSError):
            image_data.create("Набор", [("broken.jpg", io.BytesIO(b"invalid"))], self.root)
        self.assertEqual(len(list(self.root.iterdir())), 1)

    @unittest.skipIf(torch is None, "Нужен PyTorch")
    def test_generators_resume_test_and_png(self):
        from backend.image_worker import run
        import base64
        for variant in ["vae","ddpm","dcgan","cgan"]:
            with self.subTest(variant=variant):
                folder = self.root.parent/variant
                folder.mkdir()
                cfg = dict(variant=variant, device="cpu", steps=50, seed=42, size=64 if variant=="vae" else 32,
                           channels=1 if variant=="dcgan" else 3, dataset=self.summary["id"], batch=8, epochs=1,
                           rate=.0002, beta=.001, spectral=True, flip=True)
                (folder/"config.json").write_text(json.dumps(cfg))
                first = run(folder,"train",root=self.root)
                second = run(folder,"resume",root=self.root)
                self.assertEqual(first["history"],second["history"][:1])
                self.assertEqual(len(second["history"]), 2)
                self.assertIsNotNone(run(folder,"test",root=self.root)["test"])
                with self.assertRaises(ValueError):
                    run(folder,"resume",root=self.root)
                images = run(folder,"predict",dict(count=6, seed=42, solver="ddim"),self.root)["images"]
                self.assertEqual(images,second["preview"])
                with Image.open(io.BytesIO(base64.b64decode(images[0].split(",")[1]))) as result:
                    self.assertEqual(result.size, (cfg["size"],)*2)
                    self.assertEqual(result.mode,"L" if cfg["channels"] == 1 else "RGB")
