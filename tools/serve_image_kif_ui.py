"""Source-tree launcher for the same server used by the installed package."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shogi_gazo_desktop._tools.serve_image_kif_ui import *  # noqa: F401,F403,E402

if __name__ == "__main__":
    main()
