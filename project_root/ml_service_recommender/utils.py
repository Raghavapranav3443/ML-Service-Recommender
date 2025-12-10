"""utils.py
Small utility functions.
"""
import json
from pathlib import Path

def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))
