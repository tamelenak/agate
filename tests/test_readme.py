"""Verify that the Quick start examples in README.md execute end-to-end."""

import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import anndata as ad
import pandas as pd
import pytest
from conftest import make_pair

import agate_sc

README = Path(__file__).resolve().parents[1] / "README.md"

pytestmark = pytest.mark.skipif(not README.exists(), reason="README.md not present")


def test_readme_quickstart_python_and_cli(tmp_path, monkeypatch, capsys):
    text = README.read_text(encoding="utf-8")
    section = text.split("## Quick start", 1)[1].split("\n## ", 1)[0]
    py_blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    sh_blocks = re.findall(r"```bash\n(.*?)```", section, flags=re.DOTALL)
    assert len(py_blocks) == 1
    assert len(sh_blocks) == 1

    tissue, atlas = make_pair(n_tissue=80, n_atlas=90, n_filler=40)
    tissue.write_h5ad(tmp_path / "tissue.h5ad")
    atlas.write_h5ad(tmp_path / "atlas.h5ad")

    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(compile(py_blocks[0], str(README), "exec"), ns, ns)
    out_py = ns["tissue"]
    assert isinstance(out_py.obs["agate_label"].dtype, pd.CategoricalDtype)
    assert {"agate_label", "agate_confidence"} <= set(out_py.obs)
    assert "agate_proba" in out_py.obsm and "agate_report" in out_py.uns

    cand = Path(sys.executable).with_name("agate")
    agate_exe = str(cand) if cand.exists() else shutil.which("agate")

    ran_annotate = False
    ran_version = False
    for line in sh_blocks[0].splitlines():
        cmd = line.strip()
        if not cmd or cmd.startswith("#"):
            continue
        parts = shlex.split(cmd)
        assert parts[0] == "agate"
        if len(parts) > 1 and parts[1] == "annotate":
            ran_annotate = True
        if agate_exe is not None:
            proc = subprocess.run([agate_exe, *parts[1:]], cwd=tmp_path, check=True, capture_output=True, text=True)
            out_text = proc.stdout
        elif parts[1:] == ["--version"]:
            capsys.readouterr()
            with pytest.raises(SystemExit) as exc:
                agate_sc.api.main(parts[1:])
            assert exc.value.code == 0
            out_text = capsys.readouterr().out
        else:
            capsys.readouterr()
            assert agate_sc.api.main(parts[1:]) == 0
            out_text = capsys.readouterr().out
        if "--version" in parts:
            ran_version = True
            assert f"agate {agate_sc.__version__}" in out_text
    assert ran_annotate and ran_version

    out_cli = ad.read_h5ad(tmp_path / "out.h5ad")
    assert isinstance(out_cli.obs["agate_label"].dtype, pd.CategoricalDtype)
    assert {"agate_label", "agate_confidence"} <= set(out_cli.obs)
    assert "agate_proba" in out_cli.obsm
