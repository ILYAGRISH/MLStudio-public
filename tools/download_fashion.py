"""Fashion-MNIST: оригинальные архивы Zalando, MD5 из torchvision.datasets.FashionMNIST."""
import argparse
from pathlib import Path

from . import download_mnist as idx

ROOT = Path(__file__).resolve().parents[1] / "storage/datasets/fashion"
META = dict(title="Fashion-MNIST", lecture="L13", url="https://github.com/zalandoresearch/fashion-mnist")
BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
HASHES = {
    "train-images-idx3-ubyte.gz": (26421880, "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
    "train-labels-idx1-ubyte.gz": (29515, "25c81989df183df01b3e8a0aad5dffbe"),
    "t10k-images-idx3-ubyte.gz": (4422102, "bef4ecab320f06d8554ea6380940ec79"),
    "t10k-labels-idx1-ubyte.gz": (5148, "bb300cfdad3c16e7a12a480ee83cd310"),
}
FILES = tuple(dict(spec, url=BASE + spec["name"], bytes=HASHES[spec["name"]][0],
                   md5=HASHES[spec["name"]][1]) for spec in idx.FILES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    run = idx.verify_dataset if parser.parse_args().offline else idx.download_dataset
    run(ROOT, FILES, metadata=META)
    print("OK Fashion-MNIST · 70 000 изображений")
