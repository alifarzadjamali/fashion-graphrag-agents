"""Project-wide paths and stable defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_IMAGE_PATH = DATA_DIR / "sample_images" / "test.jpg"
DEFAULT_REQUEST = "What goes with this outfit for a smart casual dinner?"
DEFAULT_GRAPH_PATH = DATA_DIR / "style_graph.json"
DEFAULT_MEMORY_PATH = PROJECT_ROOT / ".memory" / "preferences.sqlite"
