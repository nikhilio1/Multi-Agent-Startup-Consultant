"""StartupIQ entry point.  From the project root:
    python -m streamlit run examples/streamlit_page.py
API keys are entered in the app's sidebar (environment variables are only a fallback)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from startupiq.ui.app import main  # noqa: E402

main()
