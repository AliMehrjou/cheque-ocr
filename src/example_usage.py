import json
import sys
from pathlib import Path
import cv2
from cheque_engine import ChequeOCREngine


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/example_usage.py <path_to_cheque_image>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    models_dir = Path(__file__).resolve().parent.parent / "models"

    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    engine = ChequeOCREngine(str(models_dir), num_threads=4)
    result = engine.process(img)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
