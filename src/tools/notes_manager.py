from datetime import datetime
from pathlib import Path
from langchain_core.tools import tool


def make_notes_tools(notes_dir: Path):
    """Factory that binds notes tools to a specific directory.

    Returns (save_note, read_notes) — both LangChain tools.
    """
    notes_dir = Path(notes_dir)
    notes_dir.mkdir(parents=True, exist_ok=True)

    @tool
    def save_note(text: str) -> str:
        """Save a short note to the user's session notes."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            path = notes_dir / f"{timestamp}.md"
            path.write_text(text, encoding="utf-8")
            return f"Note saved to {path.name}"
        except OSError as e:
            return f"Error: could not save note: {e}"

    @tool
    def read_notes() -> str:
        """Read all session notes, sorted by creation order."""
        try:
            files = sorted(notes_dir.glob("*.md"))
            if not files:
                return "No notes found."
            chunks = []
            for f in files:
                chunks.append(f"--- {f.name} ---\n{f.read_text(encoding='utf-8')}")
            return "\n\n".join(chunks)
        except OSError as e:
            return f"Error: could not read notes: {e}"

    return save_note, read_notes
