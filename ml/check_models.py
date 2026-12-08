"""Exit 0 if every model file exists and was trained with the installed scikit-learn."""
import json
import sys

import sklearn

from ml.common import MODEL_DIR

ok = True
for key in ("stage1", "stage2", "stage3"):
    meta = MODEL_DIR / f"{key}_meta.json"
    if not (MODEL_DIR / f"{key}.joblib").exists() or not meta.exists():
        print(f"{key}: model file missing")
        ok = False
        continue
    v = json.loads(meta.read_text(encoding="utf-8")).get("sklearn_version")
    if v != sklearn.__version__:
        print(f"{key}: trained with scikit-learn {v}, installed {sklearn.__version__}")
        ok = False
sys.exit(0 if ok else 1)
