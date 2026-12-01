"""
Load SSS/configs/config.yaml.
"""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"

def get_config(path=DEFAULT_CONFIG):
    # load config from yaml file
    cfg_path = Path(path)
    with cfg_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)
