import subprocess
import sys

import pytest

from kicraft.eval.electrical_baseline import compare, inventory
from kicraft.tuning.benchmark import BENCHMARK_PROMPTS


@pytest.mark.parametrize("change", ["append", "swap", "space"])
def test_corpus_drift(monkeypatch, change):
    # Build the acceptance contract module before perturbing its import-time input.
    assert len(list(inventory())) == 34
    entries = BENCHMARK_PROMPTS.copy()
    if change == "append":
        entries.append(entries[0])
    elif change == "swap":
        entries[0], entries[1] = entries[1], entries[0]
    else:
        entries[0] = dict(entries[0], brief=entries[0]["brief"] + " ")
    monkeypatch.setattr("kicraft.tuning.benchmark.BENCHMARK_PROMPTS", entries)
    with pytest.raises(ValueError):
        list(inventory())


@pytest.mark.parametrize(
    "action",
    [
        "import socket; socket.socket()",
        "def chat_with_tools(): pass\nchat_with_tools()",
        "def call_stage_provider(): pass\ncall_stage_provider()",
        "def audit_architecture(): pass\naudit_architecture()",
    ],
)
def test_offline_boundary(action):
    script = "from kicraft.eval.electrical_offline import isolate\nisolate()\n" + action
    flags = ["-S"] if sys.flags.no_site else []
    result = subprocess.run([sys.executable, "-B", *flags, "-c", script], capture_output=True)
    assert result.returncode and b"OfflineViolation" in result.stderr


def test_first_difference_excludes_timing_only():
    row = dict(slug="example", graph_sha256="a", elapsed_s=1)
    before = dict(cases=[row], controls={})
    after = dict(cases=[dict(row, elapsed_s=2)], controls={})
    assert compare(before, after) is None
    after["cases"][0]["graph_sha256"] = "b"
    assert compare(before, after) == "example.graph_sha256"
