from collections import OrderedDict
from threading import Lock
from typing import Optional, Tuple

from backend.core.schemas import ShapExplanation

Key = Tuple[int, str, str]  # transaction id, model version, feature version


class ShapCache:
    """Thread-safe LRU cache for SHAP explanations."""

    def __init__(self, maxsize: int = 1000):
        self.cache: OrderedDict[Key, ShapExplanation] = OrderedDict()
        self.maxsize = maxsize
        self.lock = Lock()

    def get(self, key: Key) -> Optional[ShapExplanation]:
        with self.lock:
            if key not in self.cache:
                return None
            self.cache.move_to_end(key)
            return self.cache[key]

    def put(self, key: Key, explanation: ShapExplanation) -> None:
        with self.lock:
            self.cache[key] = explanation
            self.cache.move_to_end(key)
            if len(self.cache) > self.maxsize:
                self.cache.popitem(last=False)
