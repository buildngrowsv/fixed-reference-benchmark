import os
from pathlib import Path
DATA = Path(os.environ.get("PROGRAM_DATA", "data"))
RAW = DATA / "raw"
