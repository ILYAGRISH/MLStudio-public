import json
import urllib.request
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / "storage/datasets/anscombe"
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/anscombe.csv"
if __name__ == "__main__":
    target = folder / "raw/anscombe.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        data = urllib.request.urlopen(url, timeout=30).read()
        if not data.startswith(b"dataset,x,y") or len(data.splitlines()) != 45:
            raise ValueError("Invalid Anscombe dataset")
        target.write_bytes(data)
    (folder / "source.json").write_text(json.dumps(dict(title="Anscombe", url=url, raw="raw/anscombe.csv")), encoding="utf8")
