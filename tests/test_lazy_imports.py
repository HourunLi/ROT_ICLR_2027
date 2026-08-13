"""Regression tests for lazy torch loading in `rot_extensions/__init__.py`.

These must run in fresh subprocesses: within one pytest session, other test
modules (e.g. test_losses_torch.py) import torch at collection time, so an
in-process `"torch" not in sys.modules` check would pass or fail depending on
test ordering rather than on the behavior actually being tested. A fresh
subprocess has no such contamination.

The underlying bug this protects against: `rot_extensions/__init__.py` used
to eagerly `from .losses import ...` at module load, so even
`from rot_extensions.negative_sampling import RotSample` (a module with zero
torch dependency) forced a `torch` import via the package `__init__.py`,
which Python always runs before any submodule code. In a sandboxed
environment where torch is installed but fails to *initialize* (e.g. an OMP
shared-memory error), that failure is not a `ModuleNotFoundError` and is not
caught by the `try/except ModuleNotFoundError` guards inside
losses.py/self_forcing.py, so it crashed pure-Python negative-sampling usage
that never touches a tensor.
"""

from __future__ import annotations

import subprocess
import sys

import pytest


def _run(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_negative_sampling_submodule_import_does_not_load_torch():
    output = _run(
        "import sys\n"
        "import rot_extensions.negative_sampling\n"
        "print('torch' in sys.modules)\n"
    )
    assert output == "False"


def test_bare_package_import_does_not_load_torch():
    output = _run("import sys\nimport rot_extensions\nprint('torch' in sys.modules)\n")
    assert output == "False"


def test_negative_sampling_top_level_reexport_does_not_load_torch():
    output = _run(
        "import sys\n"
        "from rot_extensions import RotSample, make_order_negatives\n"
        "print('torch' in sys.modules)\n"
    )
    assert output == "False"


def test_accessing_a_loss_export_lazily_loads_torch():
    pytest.importorskip("torch")
    output = _run(
        "import sys\n"
        "import rot_extensions\n"
        "before = 'torch' in sys.modules\n"
        "rot_extensions.ROTAlignmentLoss\n"
        "after = 'torch' in sys.modules\n"
        "print(before, after)\n"
    )
    assert output == "False True"


def test_unknown_attribute_still_raises_attribute_error():
    with pytest.raises(subprocess.CalledProcessError):
        _run("import rot_extensions\nrot_extensions.definitely_not_a_real_export\n")
