import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_engine.pipeline import run
if __name__ == "__main__":
    print(run())
