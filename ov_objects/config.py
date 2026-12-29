"""One settings file for the live node and the offline scripts."""
from pathlib import Path

import yaml

from .association import Matcher
from .changes import ChangeConfig
from .object_map import MapConfig


class Config:
    def __init__(self, folder, overrides=()):
        """overrides: texts like 'map.near=0.08', for experiments."""
        folder = Path(folder)
        self.raw = yaml.safe_load((folder / "objects.yaml").read_text())
        for text in overrides:
            path, value = text.split("=", 1)
            section, key = path.split(".")
            self.raw[section][key] = type(self.raw[section][key])(value)
        self.vocabulary = yaml.safe_load((folder / "vocabulary.yaml").read_text())["vocabulary"]

    def matcher(self, mode):
        return Matcher(mode, **self.raw["matcher"])

    @property
    def map(self):
        return MapConfig(**self.raw["map"])

    @property
    def changes(self):
        return ChangeConfig(**self.raw["changes"])

    def perception(self, K, source, true_ids=None):
        """source: 'yoloe' for detected masks, 'truth' for masks cut with dataset IDs."""
        from .perception import FramePerception, SiglipDescriber, YoloeDetector, limit_gpu_memory
        m = self.raw["models"]
        limit_gpu_memory(m["gpu_memory_fraction"])
        detector = None
        if source == "yoloe":
            detector = YoloeDetector(self.vocabulary, m["detector"], m["confidence"], m["image_size"])
        elif source != "truth":
            raise ValueError("source must be 'yoloe' or 'truth'")
        return FramePerception(K, SiglipDescriber(m["descriptor"]), detector, self.vocabulary, true_ids,
                               **self.raw["perception"])


def default_folder():
    """The config folder of the source tree or of the installed package."""
    local = Path(__file__).resolve().parents[1] / "config"
    if local.is_dir():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("open_vocab_objects_ros")) / "config"
