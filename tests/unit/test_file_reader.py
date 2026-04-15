from pathlib import Path
import pytest
from src.tools.file_reader import read_file


def test_read_file_returns_content(tmp_path: Path):
    target = tmp_path / "sample.py"
    target.write_text("print('hello')\n", encoding="utf-8")
    result = read_file.invoke({"path": str(target)})
    assert "print('hello')" in result


def test_read_file_missing_returns_error_message(tmp_path: Path):
    missing = tmp_path / "does_not_exist.py"
    result = read_file.invoke({"path": str(missing)})
    assert "not found" in result.lower()


def test_read_file_directory_returns_error(tmp_path: Path):
    result = read_file.invoke({"path": str(tmp_path)})
    assert "not a file" in result.lower()


def test_read_file_oserror_returns_error_string(tmp_path: Path):
    from unittest.mock import patch
    target = tmp_path / "file.py"
    target.write_text("x = 1", encoding="utf-8")

    with patch("pathlib.Path.read_text", side_effect=PermissionError("Permission denied")):
        result = read_file.invoke({"path": str(target)})

    assert "error" in result.lower()
    assert isinstance(result, str)
