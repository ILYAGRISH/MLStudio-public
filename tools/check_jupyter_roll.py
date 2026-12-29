#!/usr/bin/env python3
"""JUPYTER-ROLL: offline check of real local kernels for all 15 lectures.

Run with the production interpreter:  .venv\\Scripts\\python.exe tools\\check_jupyter_roll.py
Optional:                              ... tools\\check_jupyter_roll.py --all-l01

Only pinned notebook cells (SHA-256 checked before execution) are run.  All
writable paths, module ROOT/DATA targets, caches and the IPython profile point
to a fresh TEMP directory.  No dataset inputs are copied: the check runs as a
clean installation, and the selected cells themselves need no input files.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from textwrap import dedent

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[1]
VENV_PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
LIVE_ENV = (REPO / ".venv-live").resolve()
HEADERS = {"Origin": "http://127.0.0.1", "X-MLStudio": "live"}
BASE_URL = "http://127.0.0.1"




class RollError(RuntimeError):
    pass


def need(condition: bool, message: str) -> None:
    if not condition:
        raise RollError(message)


def short(value: object, limit: int = 800) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "…"


# Kernel-side runtime guard, loaded through sitecustomize.py from TEMP.
GUARD_SOURCE = r'''"""Offline guard for isolated JUPYTER-ROLL kernels."""
import ipaddress, os, socket, subprocess

_LOCAL = {"", "localhost", "::1", socket.gethostname().lower()}

def _loopback(host):
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    host = str(host).strip().rstrip(".").lower()
    if host in _LOCAL or host.startswith("127."):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False

def _deny(address):
    if address and not _loopback(address[0]):
        raise OSError("network access is disabled in the JUPYTER-ROLL sandbox")

_connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex
_getaddrinfo, _create = socket.getaddrinfo, socket.create_connection

def connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        _deny(address)
    return _connect(self, address)

def connect_ex(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6) and address and not _loopback(address[0]):
        return 101
    return _connect_ex(self, address)

def getaddrinfo(host, *args, **kwargs):
    if host not in (None, "") and not _loopback(host):
        raise socket.gaierror("DNS lookups are disabled in the JUPYTER-ROLL sandbox")
    return _getaddrinfo(host, *args, **kwargs)

def create_connection(address, *args, **kwargs):
    _deny(address)
    return _create(address, *args, **kwargs)

socket.socket.connect = connect
socket.socket.connect_ex = connect_ex
socket.getaddrinfo = getaddrinfo
socket.create_connection = create_connection

def _blocked(*args, **kwargs):
    raise RuntimeError("subprocess/shell access is disabled in the JUPYTER-ROLL sandbox")

# Keep Popen a class: asyncio.windows_utils subclasses it during import.
subprocess.Popen.__init__ = _blocked
os.system = os.popen = _blocked
for _name in ("posix_spawn", "posix_spawnp", "spawnl", "spawnle", "spawnlp",
              "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe"):
    if hasattr(os, _name):
        setattr(os, _name, _blocked)
'''

# Static admission: nothing reaches a kernel unless it is plain, offline CPU Python.
BAD_MODULES = {
    "subprocess", "socket", "urllib", "http", "requests", "httpx", "aiohttp",
    "ftplib", "smtplib", "telnetlib", "xmlrpc", "pip", "ensurepip", "venv",
    "ctypes", "multiprocessing", "concurrent", "joblib", "pickle", "dill",
    "cloudpickle", "datasets", "huggingface_hub", "openai", "anthropic",
    "llama_cpp", "torch.hub",
}
BAD_NAMES = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
             "get_ipython", "exit", "quit", "help"}
BAD_ATTRS = {
    "system", "popen", "startfile", "Popen", "posix_spawn", "posix_spawnp",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp",
    "spawnvpe", "urlopen", "urlretrieve", "create_connection", "savefig",
    "to_csv", "to_pickle", "to_json", "to_excel", "to_parquet", "write_text",
    "write_bytes", "unlink", "rmtree", "mkdir", "makedirs", "rename", "replace",
    "remove", "write", "writelines", "load", "loads", "from_pretrained", "download",
    "cuda", "read_csv", "read_table", "read_pickle", "read_json", "read_excel", "open",
}


def validate_code(source: str, label: str) -> None:
    need(isinstance(source, str) and bool(source.strip()), f"{label}: empty source")
    need(not re.search(r"(?m)^\s*[!%]", source), f"{label}: shell/magic line forbidden")
    need(not re.search(r"(?i)\b(?:https?|ftp|file)://", source), f"{label}: URL literal forbidden")
    need(not re.search(r"(?i)\bcuda\b", source), f"{label}: CUDA reference forbidden")
    need(not re.search(r"(?i)\b(?:pip|conda)\s+install\b", source), f"{label}: package install forbidden")
    try:
        tree = ast.parse(source, filename=label, mode="exec")
    except SyntaxError as exc:
        raise RollError(f"{label}: not valid Python: {exc}") from exc
    for node in ast.walk(tree):
        roots = ([a.name for a in node.names] if isinstance(node, ast.Import)
                 else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for root in roots:
            low = root.lower()
            need(low not in BAD_MODULES and not any(low.startswith(f"{m}.") for m in BAD_MODULES),
                 f"{label}: forbidden import {root!r}")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                need(func.id not in BAD_NAMES, f"{label}: forbidden call {func.id}()")
            if isinstance(func, ast.Attribute):
                need(func.attr not in BAD_ATTRS, f"{label}: forbidden call .{func.attr}()")
        if isinstance(node, ast.keyword) and node.arg == "n_jobs":
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                raise RollError(f"{label}: n_jobs must be the literal 1") from None
            need(value == 1, f"{label}: n_jobs={value!r} exceeds the one-CPU budget")


# ---------------------------------------------------------------------------
# Pinned cells.  Keys are original positions in MSU/L*.ipynb; hashes are
# SHA-256 of ''.join(cell["source"]).strip().encode("utf-8").
# Every probe runs in the same kernel and checks the real values produced.
# ---------------------------------------------------------------------------

def P(name, cells, hashes, probe, stream, *, prelude="", expects=None):
    return dict(name=name, cells=cells, hashes=hashes, probe=dedent(probe).strip(),
                stream=stream, prelude=dedent(prelude).strip(), expects=expects or {})


PLANS = {
    0: P("L01 Intro", (122, 149), {
        122: "cc696fc04317a6bbf055d00cf0e77e99ebc8633bf94ed32da6bd3374861850cf",
        149: "1277fffff8566871c86ce763e16cb744ac58c8f606c9c3f4ff6ad7e3819e45c2",
    }, """
        assert x.shape == (178, 13) and sorted(int(v) for v in set(y)) == [0, 1, 2]
        assert 0.6 <= float(accuracy) < 1.0 and int(knn.n_neighbors) == 6
        print("ROLL-OK L01", tuple(x.shape), round(float(accuracy), 4))
    """, 'print("ROLL-STREAM L01", tuple(x.shape), round(float(accuracy), 4))',
       expects={149: (r"Accuracy:\s*\d+\.\d+%",)}),
    1: P("L02 Linear models", (242, 244, 250, 254, 256, 267), {
        242: "350364b6c432b89c213ddfc272a4b76dee357f310f15ac8676e6b43b5cdf760a",
        244: "45ba8f1cb455f3f7403e7303fedea385dc9659bb765bba5819f39abec1da71ac",
        250: "25aff2028e0e20058d2277820e09b1c3ff598d4ad47a7b39ec23ff82de505df3",
        254: "1fdd07728f19dde88ca610970eb5977883953bb938112d7176b4891689534469",
        256: "436ba2519916469794a4d5ee750a433617c500787fcac62003d5478640197ffb",
        267: "f5de740e333eafd044fae42fa597c02617525150b984a4c47b88bcb9666c5686",
    }, """
        import numpy as np
        assert p.shape == pred_prob.shape == (1, 3) and np.isfinite(p).all() and np.isfinite(pred_prob).all()
        assert abs(float(p.sum()) - 1) < 1e-9 and int(np.argmax(p)) == 2 and abs(float(p[0, 2]) - 1) < 1e-9 and abs(float(p[0, 0])) < 1e-100
        assert abs(float(pred_prob.sum()) - 1) < 1e-9 and int(np.argmax(pred_prob)) == 0 and abs(float(pred_prob[0, 0]) - 0.86905) < 0.002
        loss_value = cross_entropy_loss(pred_prob, true_prob)
        assert abs(float(loss_value) - 0.1404) < 0.002 and np.argmax(logits, axis=1).tolist() == [0]
        print("ROLL-OK L02", p.round(4).tolist(), pred_prob.round(4).tolist(), round(float(loss_value), 4))
    """, 'print("ROLL-STREAM L02", p.round(3).tolist())', expects={
        244: (r"Predicted class = 0 \(Cat\)",),
        250: (r"Sum = 1\.00",),
        254: (r"nan",),
        256: (r"logits = \[\[123 456 789\]\]", r"probabilities = \[\["),
        267: (r"Cross-entropy loss = 0\.14\d",),
    }),
    2: P("L03 Classic ML", (104, 106, 108, 110, 112), {
        104: "5e80f7e6b3582013f7e2131f4154165840f88db33dee9132f1ebad6b139aa8f1",
        106: "e15b9d048e133f066b0c2d2ba4666c81908a4e5f48884d81a626c0bbcb505677",
        108: "a6e4ad4e031c85485ade0eaee178dc62183968e68444cd233c257915d9d03f54",
        110: "ceb24ad87ad43e207d619a147a395c269a0e36d9a940635584a8763d8db179a2",
        112: "c74479ecd7da80484484ee20219641ccb53ba3df918f3e3acf53b1b0c96bc20d",
    }, """
        import numpy as np
        assert int(size) == 1500 and np.asarray(y).shape == (1500,) and np.isin(np.asarray(y_pred1), [0, 1]).all()
        assert all(0.55 <= float(q) <= 0.82 for q in (qual1, qual2, qual3))
        assert abs(float(qual1) - float(qual2)) < 0.10 and abs(float(qual3) - 0.75) < 0.08
        print("ROLL-OK L03", round(float(qual1), 4), round(float(qual2), 4), round(float(qual3), 4))
    """, 'print("ROLL-STREAM L03", round(float(qual3), 3))', expects={
        104: (r"shape y: \(1500,\)",),
        110: (r"qual1: \d\.\d{3}", r"qual2: \d\.\d{3}", r"qual3: \d\.\d{3}"),
        112: (r"qual2 - qual1: -?\d\.\d{3}", r"qual3 - qual2: -?\d\.\d{3}"),
    }),
    3: P("L04 Feature engineering", (149, 150, 152, 154), {
        149: "b016f2530e091ac36665d5c141478c7fbec9d5683c8257df10b62cd571bc6514",
        150: "801c97aa7ff7596eb8ecc41efcd77b02d9816a5a00ff867408f70f85efc993ea",
        152: "9b0cccf4f87eb7d3463b8717067749e4f66fb72efd462ed0ec2da5226059c488",
        154: "935495144e4df9f75697b6028b2682ed3df1d5bdf91d667a008d628fc05f4486",
    }, """
        import numpy as np
        assert np.array_equal(weekdays, [1, 2, 3, 4, 5, 6, 7])
        assert abs(float(dist_mon_tue) - (2 - 2 * np.cos(2 * np.pi / 7))) < 1e-12 and abs(float(dist_sun_mon) - float(dist_mon_tue)) < 1e-9
        assert abs(float(dist_mon_wed) - (2 - 2 * np.cos(4 * np.pi / 7))) < 1e-12 and abs(float(dist_fri_sun) - float(dist_mon_wed)) < 1e-9
        print("ROLL-OK L04", tuple(weekdays.shape), round(float(dist_mon_tue), 4), round(float(dist_mon_wed), 4))
    """, 'print("ROLL-STREAM L04", round(float(dist_mon_tue), 3), round(float(dist_mon_wed), 3))',
       prelude="import numpy as np\nimport matplotlib.pyplot as plt\n", expects={
        149: (r"\[1 2 3 4 5 6 7\]",),
        152: (r"Mon-Tue = 0\.75", r"Sun-Mon = 0\.75"),
        154: (r"Mon-Wed = 2\.45", r"Fri-Sun = 2\.45"),
    }),
    4: P("L05 Neural networks", (153, 158), {
        153: "38ec65cff1d47319ad18c47f70ba10a15265baa273801720d7546a3f71c96e12",
        158: "4b33f98ddcd1acb7edcde5bb77000afc6f8c55deb1da00d1469b22a0e32a39df",
    }, """
        assert abs(float(MSE.item()) - 7.5) < 1e-6 and abs(float(W.grad.item()) + 15.0) < 1e-6
        assert x_train.tolist() == [1.0, 2.0, 3.0, 4.0]
        print("ROLL-OK L05", round(float(MSE.item()), 4), round(float(W.grad.item()), 4))
    """, 'print("ROLL-STREAM L05", round(float(MSE.item()), 3), round(float(W.grad.item()), 3))',
       prelude="import torch\n", expects={153: (r"MSE = 7\.5",), 158: (r"-15", r"-30")}),
    5: P("L06 CNN", (147,), {
        147: "ce0b9ef5a9c6a962a233cb664f4b3c2b32d7bac78faa8f22d20a2b33263c12a6",
    }, """
        assert torch.allclose(max_pool(input), torch.tensor([[[[6.0, 8.0], [3.0, 4.0]]]]))
        assert torch.allclose(avg_pool(input), torch.tensor([[[[3.25, 5.25], [2.0, 2.0]]]]))
        assert tuple(max_pool(input).shape) == (1, 1, 2, 2)
        print("ROLL-OK L06", max_pool(input).tolist(), avg_pool(input).tolist())
    """, 'print("ROLL-STREAM L06", max_pool(input).flatten().tolist())', prelude="import torch\n",
       expects={147: (r"Max pooling:\s+tensor\(", r"Average pooling:\s+tensor\(")}),
    6: P("L07 Learning techniques", (128, 130, 137, 139), {
        128: "2dfa47307c56f8630f9e10341f75800537bda1caf9fac2668f9f70705a335975",
        130: "fb2835b13b12f4fa988bbc38b5f7bba07a720f36ca2f8afd353939beb34a7d89",
        137: "5495b7ebf3b4298c1d7a0015b011ab7ea1fae3bca9873ded931c313cb21a685f",
        139: "dbf3850d3c7b3506738c176fcb0d0260e001945e8f4b6d58d49f6c892fd5ba21",
    }, """
        assert len(means) == 10000 and np.isfinite(ema)
        assert abs(float(ema) - 2.0) < 0.15 and abs(float(means.mean()) - 2.0) < 0.15
        assert abs(float(ema) - float(means.mean())) < 0.12
        print("ROLL-OK L07", len(means), round(float(ema), 6), round(float(means.mean()), 6))
    """, 'print("ROLL-STREAM L07", round(float(ema), 4), round(float(means.mean()), 4))',
       expects={137: (r"^\d\.\d{8}$",), 139: (r"^\d\.\d{8}$",)}),
    7: P("L08 NN architectures", (86,), {
        86: "00c69319294de3873c655dc93d2f00556b38f67a0c2271ee29a7ae1cd09508e9",
    }, """
        import torch
        expected = dummy_input.mean(dim=(2, 3), keepdim=True)
        assert tuple(gap(dummy_input).shape) == (1, 3, 1, 1) and tuple(out.shape) == (1, 3)
        assert torch.allclose(gap(dummy_input), expected, atol=1e-6) and torch.allclose(out, expected.flatten(1), atol=1e-6)
        print("ROLL-OK L08", tuple(out.shape))
    """, 'print("ROLL-STREAM L08", tuple(out.shape))', prelude="import torch\nfrom torch import nn\n",
       expects={86: (r"Raw out shape torch\.Size\(\[1, 3, 1, 1\]\)", r"Flatten out shape torch\.Size\(\[1, 3\]\)")}),
    8: P("L09 RNN", (93, 95), {
        93: "58ea66dd79e4644b47975c0565754b34a032f9f3c53707381c00ed7c0990d8dd",
        95: "e394dfac5624b79a885e2701fdc8b73a0e75e0407d67dc6b58e7889f61551c77",
    }, """
        assert tuple(out.shape) == (16, 57, 2) and tuple(h.shape) == (1, 16, 2)
        assert torch.allclose(h.permute(1, 0, 2), out[:, -1:, :]) and torch.isfinite(out).all()
        print("ROLL-OK L09", tuple(out.shape), tuple(h.shape))
    """, 'print("ROLL-STREAM L09", tuple(out.shape), tuple(h.shape))', expects={
        93: (r"Input shape:\s+torch\.Size\(\[16, 57, 3\]\)", r"Out shape:\s+torch\.Size\(\[16, 57, 2\]\)",
             r"Last hidden state shape:\s+torch\.Size\(\[1, 16, 2\]\)"),
        95: (r"h is last out: True",),
    }),
    9: P("L10 Transformers", (95, 96), {
        95: "aa62b064fd13581e79ff66d8a04b23fdaa15682ed93e718dcc82d8a937b42142",
        96: "d58a79002a99174a64dcacf617cf44eefacc453de14b4169395d62922419fc01",
    }, """
        import torch
        assert tuple(y.shape) == (1, 100, 20) and torch.isfinite(y).all()
        assert torch.allclose(y[0, 0, 0::2], torch.zeros(10), atol=1e-6) and torch.allclose(y[0, 0, 1::2], torch.ones(10), atol=1e-6)
        assert torch.allclose(pe.pe[0, 1, 0], torch.sin(torch.tensor(1.0)), atol=1e-6) and torch.allclose(pe.pe[0, 1, 1], torch.cos(torch.tensor(1.0)), atol=1e-6)
        print("ROLL-OK L10", tuple(y.shape), round(float(pe.pe[0, 1, 0]), 6))
    """, 'print("ROLL-STREAM L10", tuple(y.shape))'),
    10: P("L11 Segmentation and detection", (406,), {
        406: "134a25a43cab3857500afb19f5c0f844e09621bf3e9d1c21f17c20a87ae2a2ef",
    }, """
        assert abs(float(pres) - 7 / 11) < 1e-12 and abs(float(rec) - 7 / 10) < 1e-12
        assert precision(tp=2, fp=2) == 0.5 and recall(tp=2, fn=2) == 0.5
        print("ROLL-OK L11", round(float(pres), 4), round(float(rec), 4))
    """, 'print("ROLL-STREAM L11", round(float(pres), 2), round(float(rec), 2))',
       expects={406: (r"Precision = 0\.64", r"Recall = 0\.70")}),
    11: P("L12 Representation learning", (65, 67), {
        65: "3d4f4bc6a93f091e58f3130d2d2c5928c315b26f2291605323427f3f669aa235",
        67: "8e36b0feae494f7f562ff691d70c41125c40eb95dfb088d98570cfcac5451138",
    }, """
        assert anchor.shape == positive.shape == negative.shape == (100, 128)
        assert loss.ndim == 0 and bool(torch.isfinite(loss).item()) and float(loss) >= 0
        d_pos = 1.0 - F.cosine_similarity(anchor, positive)
        d_neg = 1.0 - F.cosine_similarity(anchor, negative)
        assert torch.allclose(loss, torch.clamp(d_pos - d_neg + 1.0, min=0.0).mean(), atol=1e-6)
        print("ROLL-OK L12", tuple(anchor.shape), round(float(loss), 4))
    """, 'print("ROLL-STREAM L12", round(float(loss), 4))', prelude="import torch\ntorch.manual_seed(0)\n",
       expects={65: (r"tensor\(", r"grad_fn="), 67: (r"tensor\(", r"grad_fn=")}),
    12: P("L13 Generative models", (15, 19), {
        15: "2d82be757ab15893165cd33faa5e4707892faa9e4504b8dd90043056a7bc1bf2",
        19: "9315a621a570bda0dbfa79bd24b44074ee5c7a62e721cc5b6e6607038a827674",
    }, """
        assert len(data) == 1000 and {"U1", "U2", "X", "Y"} <= set(data.columns) and data[["X", "Y"]].notna().all().all()
        assert abs(float(data["X"].mean())) < 0.15 and abs(float(data["Y"].mean())) < 0.15
        assert abs(float(data["X"].std()) - 1) < 0.25 and abs(float(data["Y"].std()) - 1) < 0.25 and abs(float(data["X"].corr(data["Y"]))) < 0.15
        expected_x = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        expected_y = np.sqrt(-2 * np.log(u1)) * np.sin(2 * np.pi * u2)
        assert np.allclose(data["X"].to_numpy(), expected_x) and np.allclose(data["Y"].to_numpy(), expected_y)
        print("ROLL-OK L13", round(float(data["X"].mean()), 4), round(float(data["X"].std()), 4), round(float(data["X"].corr(data["Y"])), 4))
    """, 'print("ROLL-STREAM L13", round(float(data["X"].mean()), 4))', prelude="import numpy as np\nnp.random.seed(42)\n"),
    13: P("L14 Explainability", (40, 41, 46), {
        40: "557ae5808154684a4c6cb3e82bc419193a51d0415deaa12c48e992d1231699a3",
        41: "53ba4361301b3aab882b34a62d70f7b2240e628fb4508af7cde20ae7e72416ef",
        46: "cd146df33c00c979f362cf24fa06a3c297dab22418d11790a7beb6a17b952ca8",
    }, """
        assert len(x_data) == 120 and set(gini_importance["name"]) == {"signal", "wave", "constant"}
        assert abs(float(gini_importance["feature importances"].sum()) - 1) < 1e-6
        by_name = gini_importance.set_index("name")
        top = gini_importance.sort_values("feature importances", ascending=False).iloc[0]
        assert top["name"] == "signal" and float(top["feature importances"]) > 0.8
        assert int(by_name.loc["constant", "num unique"]) == 1 and float(by_name.loc["constant", "feature importances"]) < 0.02
        assert int(by_name.loc["signal", "num unique"]) == 120
        print("ROLL-OK L14", top["name"], round(float(top["feature importances"]), 4), round(float(by_name.loc["constant", "feature importances"]), 4))
    """, 'print("ROLL-STREAM L14", gini_importance.sort_values("feature importances", ascending=False).iloc[0]["name"])',
       prelude="""
        import numpy as np
        import pandas as pd
        grid = np.linspace(-3.0, 3.0, 120)
        x_data = pd.DataFrame({"signal": grid, "wave": np.sin(7.0 * grid), "constant": np.ones_like(grid)})
        y_data = 3.0 * grid + 0.05 * np.sin(7.0 * grid)
        feature_names = x_data.columns
        del grid
    """),
    14: P("L15 RL", (202, 204, 211), {
        202: "d130c9993374a34ff9211a8a2b0408d6d3f5fc88ee75e53896ad7196991f27d6",
        204: "1d51c3fbd8b6b23759cac51c769fd45af98d81e4110c963d9e240dc1d20bfb3c",
        211: "49fb775b09839146c350646067c043ad3e71b2bf4215cd1ede2d94807471d3cd",
    }, """
        sv0 = {"start": 0.0, "goal": 0.0, "trap": 0.0}
        q_safe = get_action_value(mdp, sv0, "start", "safe", 0.9)
        q_risky = get_action_value(mdp, sv0, "start", "risky", 0.9)
        assert abs(float(q_safe) - 1.0) < 1e-12 and abs(float(q_risky) - 0.5) < 1e-12
        assert abs(float(get_new_state_value(mdp, sv0, "start", 0.9)) - 1.0) < 1e-12
        assert get_new_state_value(mdp, sv0, "goal", 0.9) == 0 and get_new_state_value(mdp, sv0, "trap", 0.9) == 0
        assert get_optimal_action(mdp, sv0, "start", 0.9) == "safe" and get_optimal_action(mdp, sv0, "goal", 0.9) is None
        sv1 = {"start": 0.0, "goal": 10.0, "trap": -2.0}
        assert abs(float(get_action_value(mdp, sv1, "start", "safe", 0.9)) - 10.0) < 1e-12
        assert abs(float(get_action_value(mdp, sv1, "start", "risky", 0.9)) - 4.1) < 1e-12
        assert get_optimal_action(mdp, sv1, "start", 0.9) == "safe"
        print("ROLL-OK L15", round(float(q_safe), 4), round(float(q_risky), 4), get_optimal_action(mdp, sv1, "start", 0.9))
    """, 'print("ROLL-STREAM L15", get_optimal_action(mdp, {"start": 0.0, "goal": 0.0, "trap": 0.0}, "start", 0.9))',
       prelude="""
        from IPython.display import clear_output

        class ToyMDP:
            # Tiny standalone MDP; the lecture cells use only its public methods.
            def get_all_states(self):
                return ["start", "goal", "trap"]
            def is_terminal(self, state):
                return state in ("goal", "trap")
            def get_possible_actions(self, state):
                return () if self.is_terminal(state) else ("safe", "risky")
            def get_next_states(self, state, action):
                if state == "start" and action == "safe":
                    return {"goal": 1.0}
                if state == "start" and action == "risky":
                    return {"goal": 0.5, "trap": 0.5}
                raise ValueError((state, action))
            def get_reward(self, state, action, next_state):
                if state == "start" and action == "safe":
                    return 1.0
                if state == "start" and action == "risky":
                    return 2.0 if next_state == "goal" else -1.0
                raise ValueError((state, action, next_state))

        mdp = ToyMDP()
    """),
}

# Two verified public MSU.AI cells of L15 omit only the trailing clear_output()
# call present in the local reviewed copy; their function AST is unchanged.
# These exact digests are allowed for cells 202 and 211 only, in addition to the
# original pins above; every other cell still has exactly one pinned digest.
L15_PUBLIC_EXTRA_HASHES = {
    202: "93ab2d490fca0286ccbb20c546f54b08dd13c98cffc954f2bf6b510842d69f4a",
    211: "0f8b9070b11418429579b6660ab74b15cb9c8419d5c1b1d40fb83c9c0a68c048",
}

# --all-l01: all 58 code cells of L01_Intro.ipynb in notebook order.
L01_ALL_HASHES = {
    122: "cc696fc04317a6bbf055d00cf0e77e99ebc8633bf94ed32da6bd3374861850cf",
    124: "33e2a480cc9bcb5af281ae24d6dec69c1cf90e79ace5db48d7f29ad7e766789c",
    126: "73835ddb0cbc0582207c7733ca2f2815fb9bb28bbb372bc2d7558ce0f6376ec7",
    138: "7b7c5051b0d30c70b0ab786f45e5bcc2b3d811c13e693243bd1598b9679c9145",
    140: "27876b9cf8fd7629572559e14f86112cba0b6a13f1de95411183fbbe95ee7e78",
    142: "9ba1db1e49118f7ff170b3115d21622e2046d87b7545f8cf747e13fe1b3e4bf0",
    144: "d90cd5ea256078111a6302009228126505e8df04cd2d9472a2b10c2a29f04b8e",
    149: "1277fffff8566871c86ce763e16cb744ac58c8f606c9c3f4ff6ad7e3819e45c2",
    154: "9e5324838fa0c055284527c496596639bf3bd7239c81eca1bae3b9d7f77f4bd1",
    162: "913fce684a6ac05aa11dc269b25c0c98c122285f69eeb503be5f76467819ce64",
    163: "8fb2a72dc1816a33c79935e18744107d1a643ccdd7f24f4dd725e7e9ac578d14",
    169: "6f15e9787ae28b9ca6c681dbe2a5b276888c2b59a8397ce6d54905ffda1ffb68",
    171: "6400b8cabfcdc84e05239ddd9f5481208944eec235463480909d6ba9419b9f9b",
    173: "7b8491725aae705df31ee80cf6c1639210f73ccbad407f71ebe189151f7fcc17",
    175: "438cdf2785249212d7be63c4f558942bc41f3b57233068557002aee93a14eb1e",
    177: "acc254e74d0e2e3e678c0a9684abdd9b91339ecd7358139793d1143fed356edb",
    182: "602a0bf373c008436696e7134769a35c6e2ec627426203cab013e7e7c1269c37",
    183: "fc37344b6e29976961b7e42934dcf71e74bdf4fe2104d4b7776f3ee9bb975bcc",
    184: "60ca7e75b0ad63bf1b98ec54d4f5b9b74a0f0ddd6f168110f1f5e730baa1e70d",
    191: "1dead912ce84987339de74ba8a1d0bf810275768364178d92fe8c128a32e9817",
    199: "6f343bb5fac4ab8fda45123ce183322fd043186b408d1db919065c8eee1cae3d",
    200: "fe1c2e9abbc1551750969f0ca78971717c969249024e8b754d11f2505f71ccda",
    201: "5921ea1ce80f1a23ac685d2909328b6676ee8b512fb8231493a19aa39506f944",
    202: "0d4fc4a78d3706edccafb665a8b2fdd9309e82c78625bb0f2b8e7bb9e1c4d21c",
    209: "3368331664b37f7ff19ce608710d434011e3cabbad24dd0e5b7ed66db1a4d33b",
    211: "b337496739e13f23a47fc65e41db7e0ce962df49bb744f649532e01422d1f1d9",
    213: "95148b0d40e233aa5c12257335a3236de5abb8c336bda145b4aa2d75e3327645",
    215: "98d6f9c85fb96c810b22c780a8d6bc09f33d4589835bcc1298333e84e39b1a5c",
    217: "a483a393069aac68e3414287cbeb48284fe3036ac7e2e248bd21de3bacaa8095",
    219: "72267c9d842b96ff8a4e59dade2b25da2d34cb22c28f3d5533fe15a3a58365e5",
    221: "c2a8d060519bd0ee4d69992b96c90ef3f464a5186231d82e1f160ac007a595d9",
    223: "840accfd08c53428b113a8e0d191f0b526b0e3e87af30f3d4026ea3706214c80",
    225: "2292309dde3ed871d6f49ad5751a3f49169c753e34d4c8296b4e042eef29433a",
    228: "9f2d4d98d33ee7ee536acb611b8431eba5d39b061544c1b7bc3482a023e3a71a",
    230: "98d6f9c85fb96c810b22c780a8d6bc09f33d4589835bcc1298333e84e39b1a5c",
    233: "a483a393069aac68e3414287cbeb48284fe3036ac7e2e248bd21de3bacaa8095",
    249: "14b851780c2914cba5090b8175f90e2919319f2618f49ed902e015eea8f56a5f",
    250: "2a328fade10bb212a58ed64c59fc3221fe4fcb47bbb6a73134abc795378794c1",
    256: "3c7aafbf1ff65f41572662c7a8b70ee16dd21a5b043f89c4114c4feff07b2280",
    263: "86076e3c0547e4c7e94c5a529d16349551f78e185e7db81769f90e1690435de0",
    278: "45b578167d44d716fe589afba93559dfad66574e6c91c3614980a090aa7001e8",
    280: "af9195982009242df96bd7e80762e52e2258018025d58e821220ae87406d53a6",
    282: "f6f5663b91422249554e354a88cf998de2d6c37e8e04f0080bb86e0414b7aef8",
    285: "ac93c641a63088d6addf506fe38a27b74d82a8289fb552f414b097647a5c25af",
    290: "541dd288d7cf223d43b6116749da9d6d16fd160ccae7f250e545e68198e3af6a",
    298: "c70f21388fb8bd7c253e16fb7006003d811f82eb8a7418cec8ab544be539ca7d",
    300: "e0881d8aab14b715761edb01a9359a46def1b470102874b9a6b39935f8951702",
    308: "35451f1d6314a2bc34c8573fc682b21c728f24c67f31d889b542261e3ef9bf4f",
    310: "3fa5b66a9ba16da3ec90fe8f2406e1532a1b667376da055055e40e86b6031ed1",
    312: "2f785acd81ac9daaa86ae8d9311004675465da6e885bd407270b4d3d2954e4b8",
    313: "4e4d19bdc60984cf9b38409ede5566197b54a78a6760d2ad7243c030b8a21ac0",
    316: "474cca83ae98814d578ed4a68a052c8c8395bf84baf7495cb0a9edff9c4150b0",
    318: "adf831c414b878c7afd06481f53d5352e7adf42656e988cd88c28d815dfa8365",
    321: "63947e4faeba17cc93dae3ada472cb909e04e024a63a9ba143bccfd8842d22ba",
    324: "d062ebaed91c952a9eb0f2b2dd116a43b86350fc5547a1309e881beefbd8212a",
    328: "17563102f3a1fdb15291ba4b408628e97485f67c1b73fd88b3dd8998361ba1b3",
    332: "6029eb9a3edf21f0713e43cee134a82c9680ad333a6fc6c2e0614abbfe22f38f",
    337: "74645b6faa493d00c2ef734f775e1db1bd5a36cbb4a89512f5486d1e616c1fa0",
}
need(len(L01_ALL_HASHES) == 58, "L01 pin table must contain 58 cells")


# ---------------------------------------------------------------------------
# TEMP sandbox and environment
# ---------------------------------------------------------------------------

def configure_environment(base: Path) -> None:
    dirs = {key: base / key for key in (
        "home", "tmp", "ipython", "mpl", "jupyter/config", "jupyter/data", "jupyter/runtime",
        "xdg/cache", "xdg/config", "xdg/data", "xdg/runtime", "cache", "appdata/local",
        "appdata/roaming", "joblib", "nltk", "torch", "hf", "pycache",
    )}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    env = {
        "HOME": dirs["home"], "USERPROFILE": dirs["home"], "APPDATA": dirs["appdata/roaming"],
        "LOCALAPPDATA": dirs["appdata/local"], "TMP": dirs["tmp"], "TEMP": dirs["tmp"], "TMPDIR": dirs["tmp"],
        "IPYTHONDIR": dirs["ipython"], "MPLCONFIGDIR": dirs["mpl"],
        "JUPYTER_CONFIG_DIR": dirs["jupyter/config"], "JUPYTER_DATA_DIR": dirs["jupyter/data"],
        "JUPYTER_RUNTIME_DIR": dirs["jupyter/runtime"], "XDG_CACHE_HOME": dirs["xdg/cache"],
        "XDG_CONFIG_HOME": dirs["xdg/config"], "XDG_DATA_HOME": dirs["xdg/data"],
        "XDG_RUNTIME_DIR": dirs["xdg/runtime"],
        "JOBLIB_TEMP_FOLDER": dirs["joblib"], "NLTK_DATA": dirs["nltk"],
        "TORCH_HOME": dirs["torch"], "HF_HOME": dirs["hf"],
        "PYTHONPYCACHEPREFIX": dirs["pycache"], "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "-1", "NVIDIA_VISIBLE_DEVICES": "none",
        "PYTHONPATH": os.pathsep.join(filter(None, [str(dirs["cache"] / "guard"), os.environ.get("PYTHONPATH", "")])),
    }
    os.environ.update({key: str(value) for key, value in env.items()})


def seed_sandbox(root: Path) -> None:
    # Clean install: no dataset inputs are copied into the sandbox.
    (root / "storage" / "live").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# In-process HTTP client
# ---------------------------------------------------------------------------

class RollClient:
    def __init__(self, live_mod):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(live_mod.router)
        self.client = TestClient(app, base_url=BASE_URL)
        self.current: int | None = None
        self.calls = 0
        self.stream_calls = 0

    def close(self) -> None:
        self.client.close()

    def get_cells(self, index: int) -> dict[int, str]:
        response = self.client.get(f"/api/live/{index}/cells", headers=HEADERS)
        self.calls += 1
        need(response.status_code == 200, f"GET cells L{index + 1:02d}: HTTP {response.status_code}: {short(response.text)}")
        data = response.json()
        need(isinstance(data, dict) and all(isinstance(data.get(k), dict) for k in ("codes", "notes", "explanations")),
             f"GET cells L{index + 1:02d}: missing codes/notes/explanations")
        codes = {}
        for key, value in data["codes"].items():
            need(str(key).isdigit() and isinstance(value, str), f"GET cells L{index + 1:02d}: bad cell {key!r}")
            codes[int(key)] = value
        return codes

    @staticmethod
    def valid(result, label: str) -> dict:
        need(isinstance(result, dict) and isinstance(result.get("ok"), bool)
             and isinstance(result.get("count"), int) and isinstance(result.get("outputs"), list),
             f"{label}: malformed kernel result: {short(result)}")
        return result

    def run(self, index: int, code: str | None, label: str) -> dict | None:
        response = self.client.post(f"/api/live/{index}/run", json={"code": code}, headers=HEADERS)
        self.calls += 1
        need(response.status_code == 200, f"{label}: HTTP {response.status_code}: {short(response.text)}")
        body = response.json()
        if code is None:
            need(body is None, f"{label}: reset must return null, got {short(body)}")
            self.current = None
            return None
        self.current = index
        return self.valid(body, label)

    def reset(self, index: int) -> None:
        self.run(index, None, f"reset L{index + 1:02d}")

    def stream(self, index: int, code: str, label: str) -> tuple[dict, str]:
        response = self.client.post(f"/api/live/{index}/run", params={"stream": "true"},
                                    json={"code": code}, headers=HEADERS)
        self.calls += 1
        self.stream_calls += 1
        need(response.status_code == 200, f"{label}: HTTP {response.status_code}: {short(response.text)}")
        need(response.headers.get("content-type", "").split(";")[0].strip().lower() == "application/x-ndjson",
             f"{label}: expected NDJSON content-type, got {response.headers.get('content-type')!r}")
        lines = [line for line in response.text.splitlines() if line.strip()]
        need(bool(lines), f"{label}: empty NDJSON stream")
        events = []
        for line in lines:
            try:
                event = json.loads(line)
            except Exception as exc:
                raise RollError(f"{label}: invalid NDJSON: {short(line)}") from exc
            need(isinstance(event, dict) and any(k in event for k in ("text", "heartbeat", "result", "error")),
                 f"{label}: unknown stream event {short(event)}")
            events.append(event)
        final = events[-1]
        need(all("result" not in e and "error" not in e for e in events[:-1]), f"{label}: early stream result")
        need("result" in final, f"{label}: stream error or missing result: {short(final)}")
        self.current = index
        streamed = "".join(str(event["text"]) for event in events if "text" in event)
        return self.valid(final["result"], label), streamed


def result_text(result: dict) -> str:
    return "\n".join(str(item["text"]) for item in result["outputs"] if "text" in item)


def describe(result: dict) -> str:
    items = []
    for item in result.get("outputs", [])[:6]:
        if "text" in item:
            items.append(f"{'stderr' if item.get('stderr') else 'stdout'}: {short(item['text'], 400)}")
        elif "image" in item:
            items.append(f"image: {len(str(item['image']))} b64 chars")
    return f"ok={result.get('ok')} count={result.get('count')} | " + " || ".join(items)


def assert_ok(result: dict, label: str, expects=(), *, allow_empty: bool = True) -> str:
    need(result["ok"] is True, f"{label}: kernel failure: {describe(result)}")
    need(all(isinstance(item, dict) for item in result["outputs"]), f"{label}: malformed output list")
    text = result_text(result)
    if not allow_empty:
        need(bool(text) or any("image" in item for item in result["outputs"]), f"{label}: no visible result")
    for pattern in expects:
        need(re.search(pattern, text, flags=re.M | re.S) is not None,
             f"{label}: output does not match {pattern!r}: {short(text)}")
    return text


def preflight(index: int, codes: dict[int, str], plan: dict) -> list[tuple[int, str]]:
    checked = []
    for cell in plan["cells"]:
        need(cell in codes, f"L{index + 1:02d}: selected cell {cell} is absent from GET codes")
        source = codes[cell]
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        pinned = [plan["hashes"][cell]]
        if index == 14 and cell in L15_PUBLIC_EXTRA_HASHES:
            pinned.append(L15_PUBLIC_EXTRA_HASHES[cell])
        need(digest in pinned,
             f"L{index + 1:02d} cell {cell}: hash {digest} != pinned {' / '.join(pinned)}")
        validate_code(source, f"L{index + 1:02d} cell {cell}")
        checked.append((cell, source))
    return checked


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def run_lecture(client: RollClient, index: int, codes: dict[int, str], plan: dict) -> int:
    label = f"L{index + 1:02d}"
    print(f"[{label}] {plan['name']}: cells {list(plan['cells'])}")
    checked = preflight(index, codes, plan)

    if plan["prelude"]:
        validate_code(plan["prelude"], f"{label} standalone inputs")
        assert_ok(client.run(index, plan["prelude"], f"{label} standalone inputs"), f"{label} standalone inputs")

    results = {}
    for cell, source in checked:
        result = client.run(index, source, f"{label} authored cell {cell}")
        expects = plan["expects"].get(cell, ())
        assert_ok(result, f"{label} authored cell {cell}", expects, allow_empty=not expects)
        results[cell] = result

    # Edit a pinned authored cell, prove the recomputation changed, then restore it.
    if index == 0:
        edited = codes[149].replace("n_neighbors=6", "n_neighbors=1", 1)
        need(edited != codes[149], "L01 edit: k=6 not found in pinned cell 149")
        validate_code(edited, "L01 edited cell 149")
        original = result_text(results[149]).strip()
        changed = client.run(0, edited, "L01 edited authored cell 149 (k=1)")
        changed_text = assert_ok(changed, "L01 edited authored cell 149", (r"Accuracy:\s*100\.00%",)).strip()
        need(changed_text != original, "L01 edit: recomputed accuracy did not change")
        restored = client.run(0, codes[149], "L01 restored authored cell 149 (k=6)")
        restored_text = assert_ok(restored, "L01 restored authored cell 149", plan["expects"][149]).strip()
        need(restored_text == original, "L01 edit: restoring original cell did not restore result")
        print("  [OK] authored edit: cell 149 k=6 -> k=1 (100.00%) -> k=6 restored")

    validate_code(plan["probe"], f"{label} result probe")
    probe = client.run(index, plan["probe"], f"{label} result probe")
    probe_text = assert_ok(probe, f"{label} result probe")
    need(f"ROLL-OK {label}" in probe_text, f"{label}: probe marker missing: {short(probe_text)}")

    validate_code(plan["stream"], f"{label} streaming probe")
    stream_result, streamed = client.stream(index, plan["stream"], f"{label} streaming probe")
    stream_text = assert_ok(stream_result, f"{label} streaming probe")
    marker = f"ROLL-STREAM {label}"
    need(marker in streamed and marker in stream_text, f"{label}: streaming marker missing: {short(streamed)}")
    print(f"  [OK] {len(checked)} authored cells, content probe, streaming probe")
    return len(checked)


def run_protocol(client: RollClient) -> int:
    done = 0

    def ok(path):
        nonlocal done
        done += 1
        print(f"  [OK] protocol: {path}")

    if client.current is not None:
        client.reset(client.current)

    r = client.run(0, "value = 20 + 22\nprint(value)", "protocol variable init")
    assert_ok(r, "protocol variable init", (r"^42$",))
    r2 = client.run(0, "print(value)", "protocol variable persists")
    assert_ok(r2, "protocol variable persists", (r"^42$",))
    need(r2["count"] == r["count"] + 1, "protocol: execution_count did not advance")
    ok("variables persist; execution_count advances")

    r = client.run(0, "value = 20 + 50\nprint(value)", "protocol edit")
    assert_ok(r, "protocol edit", (r"^70$",))
    r2 = client.run(0, "print(value)", "protocol edited value persists")
    assert_ok(r2, "protocol edited value persists", (r"^70$",))
    need(r2["count"] == r["count"] + 1, "protocol: execution_count did not advance after edit")
    ok("edited computation changes the stored value")

    assert_ok(client.run(0, 'marker = "kernel-zero"\nprint(marker)', "protocol split L01"), "split L01", (r"^kernel-zero$",))
    assert_ok(client.run(1, 'print("kernel-one", "marker" in globals(), "value" in globals())', "protocol split L02"),
              "split L02", (r"^kernel-one False False$",))
    assert_ok(client.run(1, 'marker = "kernel-one"\nprint(marker)', "protocol split L02 state"), "split L02 state", (r"^kernel-one$",))
    assert_ok(client.run(0, 'print("back-zero", "marker" in globals())', "protocol split back L01"),
              "split back L01", (r"^back-zero False$",))
    ok("switching lectures splits kernels; variables do not leak")

    assert_ok(client.run(0, "persisted = 123\nprint(persisted)", "protocol reset seed"), "reset seed", (r"^123$",))
    client.reset(0)
    assert_ok(client.run(0, 'print("persisted" in globals())', "protocol reset check"), "reset check", (r"^False$",))
    ok("reset clears variables in a fresh kernel")

    error = client.run(0, 'raise ValueError("roll-error-probe")', "protocol error")
    need(error["ok"] is False and "ValueError: roll-error-probe" in result_text(error), "protocol error: traceback missing")
    need(any(item.get("stderr") is True and "roll-error-probe" in item.get("text", "") for item in error["outputs"]),
         "protocol error: output is not marked stderr")
    after = client.run(0, 'print("recovered")', "protocol error recovery")
    assert_ok(after, "protocol error recovery", (r"^recovered$",))
    need(after["count"] == error["count"] + 1, "protocol error: execution_count did not advance")
    ok("Python exception returns ok=False + stderr traceback; kernel recovers")

    stderr = client.run(0, 'import sys\nprint("roll-stderr-probe", file=sys.stderr)', "protocol stderr")
    assert_ok(stderr, "protocol stderr")
    need(any(item.get("stderr") is True and "roll-stderr-probe" in item.get("text", "") for item in stderr["outputs"]),
         "protocol stderr: missing tagged stderr stream")
    ok("stderr stream is preserved and tagged")

    png_code = 'import matplotlib.pyplot as plt\nfig, ax = plt.subplots(figsize=(2, 2))\nax.plot([0, 1], [0, 1])\nplt.show()\n'
    validate_code(png_code, "protocol PNG")
    png_result = client.run(0, png_code, "protocol PNG")
    assert_ok(png_result, "protocol PNG")
    images = [item["image"] for item in png_result["outputs"] if "image" in item]
    need(bool(images), "protocol PNG: no image/png output")
    png = base64.b64decode(images[0], validate=True)
    need(png.startswith(b"\x89PNG\r\n\x1a\n") and png[12:16] == b"IHDR" and len(png) > 200, "protocol PNG: bad signature/IHDR")
    width, height = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    need(width > 0 and height > 0, "protocol PNG: bad dimensions")
    ok(f"inline plot produces a valid PNG ({width}x{height}, {len(png)} bytes)")

    for label, headers in (("wrong Origin", {**HEADERS, "Origin": "http://evil.invalid"}),
                           ("missing X-MLStudio", {"Origin": "http://127.0.0.1"})):
        response = client.client.post("/api/live/0/run", json={"code": 'print("MUST-NOT-RUN")'}, headers=headers)
        client.calls += 1
        need(response.status_code == 403 and "MUST-NOT-RUN" not in response.text,
             f"protocol guard {label}: expected 403 without execution, got {response.status_code}")
    ok("wrong Origin / missing X-MLStudio are rejected with 403")
    return done


def run_all_l01(client: RollClient, codes: dict[int, str]) -> int:
    print(f"[L01-full] preflight all {len(L01_ALL_HASHES)} cells")
    need(set(codes) == set(L01_ALL_HASHES), "L01-full: GET keys differ from pinned 58 code cells")
    prepared, rewritten = {}, []
    for cell in sorted(L01_ALL_HASHES):
        source = codes[cell]
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        need(digest == L01_ALL_HASHES[cell], f"L01-full cell {cell}: source hash changed")
        cpu_source = re.sub(r"\bn_jobs\s*=\s*-1\b", "n_jobs=1", source)
        if cpu_source != source:
            rewritten.append(cell)
        validate_code(cpu_source, f"L01-full cell {cell}")
        prepared[cell] = cpu_source
    need(set(rewritten) <= {213, 228}, f"L01-full: unexpected n_jobs rewrite cells {rewritten}")
    print(f"  [OK] 58 hashes + safety checks; n_jobs=-1 -> 1 in {rewritten}; CPU threads = 1")
    if client.current is not None:
        client.reset(client.current)
    # Compare deterministic examples with the displayed results in L01_Intro.ipynb.
    expected = {
        124: (r"array\(\[0, 1, 2\]\)",),
        149: (r"Accuracy: 77\.53%",),
        280: (r"ROC AUC: 0\.84\b",),
        337: (r"mean_squared_log_error overprediction: 0\.046\b",
              r"mean_squared_log_error underprediction: 0\.100\b"),
    }
    for position, cell in enumerate(sorted(prepared), start=1):
        expects = expected.get(cell, ())
        assert_ok(client.run(0, prepared[cell], f"L01-full cell {cell}"), f"L01-full cell {cell}", expects)
        if position % 10 == 0 or position == len(prepared):
            print(f"  [OK] L01-full: {position}/{len(prepared)} cells")
    return len(prepared)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-l01", action="store_true", help="also run all 58 pinned L01 cells with n_jobs=1")
    args = parser.parse_args()
    if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        print(f"ERROR: run with the real project interpreter: {VENV_PYTHON}", file=sys.stderr)
        return 2
    need((LIVE_ENV / "Scripts" / "python.exe").is_file(), f"live environment missing: {LIVE_ENV}")

    original_cwd = Path.cwd()
    temp_base = Path(tempfile.mkdtemp(prefix="mlstudio-jupyter-roll-"))
    root = temp_base / "root"
    client = live_mod = None
    code = 1
    try:
        configure_environment(temp_base)
        guard_dir = temp_base / "cache" / "guard"
        guard_dir.mkdir(parents=True, exist_ok=True)
        (guard_dir / "sitecustomize.py").write_text(GUARD_SOURCE, encoding="utf8")
        seed_sandbox(root)
        os.chdir(temp_base)
        sys.path.insert(0, str(REPO))

        # Explicit module targets; no introspection and no production data paths.
        from backend import live as live_mod, live_course, live_l02, live_l03

        need(callable(live_mod.lecture_cells) and hasattr(live_mod.pool, "submit"), "post-merge live interface missing")
        live_mod.ROOT = live_course.ROOT = live_l02.ROOT = root
        live_mod.ENV = LIVE_ENV
        live_l03.DATA = live_course.DATA = root / "storage" / "datasets"
        for module, attr in ((live_mod, "ROOT"), (live_course, "ROOT"), (live_l02, "ROOT"),
                             (live_course, "DATA"), (live_l03, "DATA")):
            need(Path(getattr(module, attr)).resolve().is_relative_to(temp_base.resolve()),
                 f"{module.__name__}.{attr} escaped TEMP")

        client = RollClient(live_mod)
        print(f"JUPYTER-ROLL TEMP root: {root}")
        authored = protocol = full_l01 = 0
        failures: list[str] = []
        for index, plan in PLANS.items():
            try:
                authored += run_lecture(client, index, client.get_cells(index), plan)
            except Exception as exc:
                failure = f"L{index + 1:02d}: {type(exc).__name__}: {exc}"
                failures.append(failure)
                print(f"[FAIL] {failure}", file=sys.stderr)
        print("[protocol] editing, variables, kernel split, reset, PNG, stderr, errors")
        try:
            protocol = run_protocol(client)
        except Exception as exc:
            failure = f"protocol: {type(exc).__name__}: {exc}"
            failures.append(failure)
            print(f"[FAIL] {failure}", file=sys.stderr)
        if args.all_l01:
            try:
                full_l01 = run_all_l01(client, client.get_cells(0))
            except Exception as exc:
                failure = f"L01-full: {type(exc).__name__}: {exc}"
                failures.append(failure)
                print(f"[FAIL] {failure}", file=sys.stderr)
        if failures:
            raise RollError(f"{len(failures)} scenario(s) failed: " + " | ".join(failures))
        print(f"JUPYTER-ROLL OK: 15 lectures, {authored} authored cell runs, {protocol} protocol scenarios, "
              f"{client.calls} HTTP calls ({client.stream_calls} streaming), {full_l01} optional L01-full cells")
        code = 0
    except Exception as exc:
        print(f"JUPYTER-ROLL FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        os.chdir(original_cwd)
        try:
            if client is not None:
                client.close()
            if live_mod is not None:
                # Kernel ZMQ calls belong to the pool thread; shutdown waits for it.
                try:
                    live_mod.pool.submit(live_mod.close).result()
                finally:
                    live_mod.pool.shutdown()
        finally:
            shutil.rmtree(temp_base, ignore_errors=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
