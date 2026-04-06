from typing import List

import numpy as np
import shapely


def intersection_over_union(p1: shapely.Polygon, p2: shapely.Polygon):
    """
    Compute Intersection over Union (IoU) for 2 shapely.Polygon objects
    """
    inter = p1.intersection(p2).area
    union = p1.union(p2).area
    return inter / union


def mean_intersection_over_union(
    p_true: List[shapely.Polygon], p_pred: List[shapely.Polygon]
):
    """
    Compute mean Intersection over Union (IoU) for true and predicted
    shapely.Polygon objects
    """
    return np.mean([
        intersection_over_union(p1, p2) for p1, p2 in zip(p_true, p_pred)
    ])
