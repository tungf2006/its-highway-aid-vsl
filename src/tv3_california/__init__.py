"""TV 3 — California AID algorithm family (Original, #7, #8) and PI-ranked Grid Search."""

from src.tv3_california.algorithms import (
    California7Detector,
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv3_california.grid_search import grid_search_california

__all__ = [
    "CaliforniaOriginalDetector",
    "California7Detector",
    "California8Detector",
    "grid_search_california",
]
