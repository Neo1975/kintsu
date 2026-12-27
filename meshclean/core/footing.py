"""Appoggio sul piano di stampa: quanta parte della base entra nel primo strato."""

import numpy as np

from .topology import cross_products

# Altezza di un primo strato comune a filamento.
FIRST_LAYER_MM = 0.2
# Le facce rivolte in giù fino a questa altezza dal punto più basso sono la base.
REACH_MM = 0.5
FACING_DOWN = np.cos(np.radians(15))
# Parte della base che deve entrare nel primo strato perché il pezzo aderisca. Da tarare.
ENOUGH = 0.8
# Di quanto conviene provare ad abbassare il modello sotto il piano, nello slicer.
SINKS_MM = np.arange(1, 7) * 0.05


def share_below(heights: np.ndarray, limit: float) -> np.ndarray:
    """Quale parte di ogni triangolo sta sotto limit, dalle altezze dei suoi vertici."""
    low, middle, high = np.sort(heights, axis=1).T
    tiny = np.finfo(float).tiny
    first = (limit - low) ** 2 / np.maximum((middle - low) * (high - low), tiny)
    last = 1 - (high - limit) ** 2 / np.maximum((high - low) * (high - middle), tiny)
    return np.select([limit >= high, limit <= low, limit < middle], [1.0, 0.0, first], last)


def footing(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """La base, con il punto più basso sul piano: superficie, e parte che il primo strato stampa.

    Lo slicer taglia ogni strato a metà altezza: dove la base sta più su, nel primo strato non c'è nulla.
    Se è poca, sink_mm dice di quanto basta abbassare il modello nello slicer, e sunk_ratio quanta ne entra così.
    """
    cross = cross_products(vertices, faces)
    double = np.linalg.norm(cross, axis=1)
    heights = vertices[:, 2][faces] - vertices[:, 2].min()
    down = (cross[:, 2] < -FACING_DOWN * double) & (heights.min(axis=1) < REACH_MM)
    heights, area = heights[down], double[down] / 2
    base = float(area @ share_below(heights, REACH_MM))

    def printed(sink: float) -> float:
        return float(area @ share_below(heights, FIRST_LAYER_MM / 2 + sink)) / base if base else 0.0

    found = {"area_mm2": base, "first_layer_mm": FIRST_LAYER_MM, "first_layer_ratio": printed(0)}
    if base and found["first_layer_ratio"] < ENOUGH:
        sink = next((float(sink) for sink in SINKS_MM.round(2) if printed(sink) >= ENOUGH), None)
        found |= {"sink_mm": sink, "sunk_ratio": None if sink is None else printed(sink)}
    return found
