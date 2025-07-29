"""Run the player-map parser over all cached vlr.gg match HTMLs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.parse_players import main
if __name__ == "__main__":
    main()
