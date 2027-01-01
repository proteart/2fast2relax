from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from protocols.merge import main, merge_repository


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def test_merge_repository_determinism_exclusions_and_binary_skip(tmp_path: Path) -> None:
    _write_text(tmp_path / "pyproject.toml", "[project]\nname = 'demo'\n")
    _write_text(tmp_path / "pkg" / "b.py", "def b() -> int:\n    return 2\n")
    _write_text(tmp_path / "pkg" / "a.md", "# A\n")
    _write_text(tmp_path / "docs" / "intro.md", "Hello\n")

    # Skipped directories
    _write_text(tmp_path / ".git" / "config", "secret\n")
    _write_text(tmp_path / "__pycache__" / "mod.py", "cached\n")
    _write_text(tmp_path / ".venv" / "lib.py", "venv\n")
    _write_text(tmp_path / ".pytest_cache" / "state", "cache\n")
    _write_text(tmp_path / "foo.egg-info" / "PKG-INFO", "meta\n")

    # Skipped artifact files
    _write_text(tmp_path / "a_relaxed.pdb", "ATOM\n")
    _write_text(tmp_path / "lig.params", "NAME LIG\n")
    _write_text(tmp_path / "old_merged.txt", "stale\n")

    # Binary file
    (tmp_path / "blob.bin").write_bytes(b"\x00\xff\xfe")

    result = merge_repository(root=tmp_path)

    out_path = tmp_path / "2fast2relax_merged.txt"
    assert Path(str(result["output"])) == out_path.resolve()
    assert out_path.is_file()
    assert result["files_merged"] == 4
    assert result["files_skipped"] == 1
    assert result["bytes"] == out_path.stat().st_size

    text = out_path.read_text(encoding="utf-8")
    headers = re.findall(r"^==================== (.+) ====================$", text, flags=re.M)
    assert headers == [
        "docs/intro.md",
        "pkg/a.md",
        "pkg/b.py",
        "pyproject.toml",
    ]
    for excluded in (
        ".git/config",
        "__pycache__/mod.py",
        ".venv/lib.py",
        ".pytest_cache/state",
        "foo.egg-info/PKG-INFO",
        "a_relaxed.pdb",
        "lig.params",
        "old_merged.txt",
        "blob.bin",
        "2fast2relax_merged.txt",
    ):
        assert f"==================== {excluded} ====================" not in text


def test_merge_repository_overwrite_idempotency_and_self_exclusion(tmp_path: Path) -> None:
    _write_text(tmp_path / "pyproject.toml", "[project]\nname = 'demo'\n")
    _write_text(tmp_path / "alpha.py", "X = 1\n")

    first = merge_repository(root=tmp_path)
    out_path = tmp_path / "2fast2relax_merged.txt"
    first_content = out_path.read_text(encoding="utf-8")

    second = merge_repository(root=tmp_path)
    second_content = out_path.read_text(encoding="utf-8")

    assert first_content == second_content
    assert first["bytes"] == second["bytes"]
    assert first["files_merged"] == second["files_merged"] == 2
    assert "2fast2relax_merged.txt" not in second_content

    custom_out = tmp_path / "snapshot.txt"
    _write_text(custom_out, "pre-existing output\n")
    custom_res = merge_repository(root=tmp_path, output_path=custom_out)
    custom_content = custom_out.read_text(encoding="utf-8")

    assert Path(str(custom_res["output"])) == custom_out.resolve()
    assert custom_content == first_content
    assert custom_res["bytes"] == first["bytes"]
    assert "snapshot.txt" not in custom_content
    assert "pre-existing output" not in custom_content


def test_merge_cli_default_padding_and_quiet_zero_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_text(tmp_path / "pyproject.toml", "[project]\nname = 'demo'\n")
    _write_text(tmp_path / "mod.py", "print('hi')\n")

    monkeypatch.setattr(sys, "argv", ["2fast2relax-merge", "--root", str(tmp_path)])
    main()
    out = capsys.readouterr().out

    assert out.startswith("\n=== 2FAST2RELAX : MERGE ===\n\n")
    assert out.endswith("\n\n")
    assert not out.endswith("\n\n\n")
    assert "\n\n\n" not in out
    assert "=== OUTPUT ===" in out

    merged_path = tmp_path / "2fast2relax_merged.txt"
    assert merged_path.is_file()
    first_content = merged_path.read_text(encoding="utf-8")

    # Mutate content to prove --quiet overwrites the file
    _write_text(merged_path, "stale content\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-merge", "--root", str(tmp_path), "--quiet"],
    )
    main()
    captured = capsys.readouterr()

    assert captured.out == ""
    assert merged_path.read_text(encoding="utf-8") == first_content


def test_merge_cli_missing_root_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "does_not_exist"
    monkeypatch.setattr(sys, "argv", ["2fast2relax-merge", "--root", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.strip()


def test_merge_repository_skips_broken_symlinks(tmp_path: Path) -> None:
    _write_text(tmp_path / "good.py", "x = 1\n")
    broken_link = tmp_path / "dangling.py"
    broken_link.symlink_to(tmp_path / "does_not_exist.py")

    result = merge_repository(root=tmp_path)
    assert result["files_merged"] == 1
    merged_text = Path(result["output"]).read_text(encoding="utf-8")
    assert "good.py" in merged_text
    assert "dangling.py" not in merged_text
