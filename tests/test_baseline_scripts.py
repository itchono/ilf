"""Tests for baseline demo CLI outputs."""

import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.nondim import MU_EARTH
from ilf.sequence import ImpulseSequence

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _simple_sequence() -> ImpulseSequence:
    radius = 7000e3
    r0 = np.array([radius, 0.0, 0.0])
    v_circ = np.sqrt(MU_EARTH / radius)
    v0 = np.array([0.0, v_circ, 0.0])
    return ImpulseSequence(
        r0=jnp.asarray(r0),
        v0=jnp.asarray(v0),
        impulse_times=jnp.asarray([0.0, 1800.0, 7200.0]),
        impulse_vals=jnp.asarray(
            [[10.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 5.0]]
        ),
        mu=MU_EARTH,
    )


@pytest.mark.parametrize(
    ("script_name", "has_table"),
    [("iccm", True), ("iqlaw", True), ("impilgen", False)],
)
def test_baseline_scripts_write_element_and_impulse_pdfs(
    tmp_path, monkeypatch, script_name, has_table
):
    spec = importlib.util.spec_from_file_location(
        f"_baseline_{script_name}", SCRIPTS_DIR / f"{script_name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seq = _simple_sequence()
    clf_values = np.array([0.5, 0.1, 0.01, 1e-7])

    def fake_propagate(*args, **kwargs):
        return seq, clf_values

    monkeypatch.setattr(
        module, "propagate_discrete_guidance", fake_propagate
    )
    out_dir = tmp_path / script_name
    module.main(["--output-dir", str(out_dir)])
    for suffix in ("trajectory", "elements", "impulses"):
        pdf = out_dir / f"{script_name}_{suffix}.pdf"
        assert pdf.exists(), pdf
        payload = pdf.read_bytes()
        assert payload.startswith(b"%PDF-"), pdf
        assert len(payload) > 1000, pdf
    table = out_dir / f"{script_name}_table.tex"
    if has_table:
        assert table.exists()
        assert "Impulse" in table.read_text(encoding="utf-8")
    else:
        assert not table.exists()
