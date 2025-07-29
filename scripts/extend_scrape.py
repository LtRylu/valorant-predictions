import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.scrape_extend import main
if __name__ == "__main__":
    main()
