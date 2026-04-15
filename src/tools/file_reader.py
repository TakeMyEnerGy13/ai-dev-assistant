from pathlib import Path
from langchain_core.tools import tool


@tool
def read_file(path: str) -> str:
    """Read a local file and return its contents as a string.

    Use this when the user asks about code in a specific file or wants you
    to review or explain a file by path.
    """
    p = Path(path)
    if not p.exists():
        return f"Error: file not found at '{path}'"
    if not p.is_file():
        return f"Error: path is not a file: '{path}'"
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: file is not UTF-8 text: '{path}'"
    except OSError as e:
        return f"Error: could not read file '{path}': {e}"
