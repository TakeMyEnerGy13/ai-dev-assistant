from pathlib import Path
from src.tools.notes_manager import make_notes_tools


def test_save_note_creates_file(tmp_path: Path):
    save_note, _ = make_notes_tools(tmp_path)
    result = save_note.invoke({"text": "remember chroma persist dir"})
    assert "saved" in result.lower()
    files = list(tmp_path.glob("*.md"))
    assert len(files) == 1
    assert "remember chroma persist dir" in files[0].read_text(encoding="utf-8")


def test_read_notes_returns_all_notes(tmp_path: Path):
    save_note, read_notes = make_notes_tools(tmp_path)
    save_note.invoke({"text": "first"})
    save_note.invoke({"text": "second"})
    result = read_notes.invoke({})
    assert "first" in result
    assert "second" in result


def test_read_notes_empty_dir(tmp_path: Path):
    _, read_notes = make_notes_tools(tmp_path)
    result = read_notes.invoke({})
    assert "no notes" in result.lower()
