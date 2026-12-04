import importlib
import sys

print(f"Python: {sys.version.split()[0]}")

# 1. Libraries
modules = {
    "ollama": "ollama",
    "pytesseract": "pytesseract",
    "cv2": "opencv-python",
    "PIL": "pillow",
    "requests": "requests",
    "bs4": "beautifulsoup4",
    "pydantic": "pydantic",
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "statsmodels": "statsmodels",
}
for mod, pkg in modules.items():
    try:
        importlib.import_module(mod)
        print(f"[OK]   {pkg}")
    except ImportError:
        print(f"[FAIL] {pkg} -> pip install {pkg}")

# 2. Tesseract + language data
import pytesseract
from pipeline import config

if config.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
try:
    langs = pytesseract.get_languages()
    print(f"[OK]   Tesseract {pytesseract.get_tesseract_version()}, langs include eng: {'eng' in langs}, fil: {'fil' in langs}")
except Exception as e:
    print(f"[FAIL] Tesseract not reachable: {e}")

# 3. Ollama + model
import ollama
try:
    names = [m.model for m in ollama.list().models]
    found = config.MODEL_NAME in names
    print(f"[{'OK' if found else 'FAIL'}]   Ollama model {config.MODEL_NAME} installed: {found}")
    if not found:
        print(f"       Installed models: {names}")
except Exception as e:
    print(f"[FAIL] Ollama not reachable (is the Ollama app running?): {e}")