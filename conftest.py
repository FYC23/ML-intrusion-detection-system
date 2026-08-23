import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import DATA_DIR  # noqa: F401 — re-exported for tests

# Ensure nfstream is importable as a mock for tests that patch it.
# Without this, @patch("nfstream.NFStreamer") fails because the nfstream
# package isn't installed in all environments (e.g., macOS CI).
import types
from unittest.mock import MagicMock

_fake_nfstream = types.ModuleType("nfstream")
_fake_nfstream.NFStreamer = MagicMock
sys.modules.setdefault("nfstream", _fake_nfstream)
