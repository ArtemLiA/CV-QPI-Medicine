from typing import Literal
from pathlib import Path

import os
import json

import numpy as np
import shapely
import cv2

from matplotlib.patches import Circle
from matplotlib.patches import Ellipse


DATA_DIR = Path("./data")


def load_json(fname):
    """
    Load content of json file
    """
    with open(fname, encoding="utf-8") as file:
        return json.load(file)


def save_json(data, fname):
    """
    Save data to json file
    """
    with open(fname, "w", encoding="utf-8") as file:
        json.dump(data, file)


def get_ellipse(x, y, radius_x, radius_y):
    """
    Get shapely.Polygon object represents ellipse
    """
    center = shapely.Point(x, y)
    circle = center.buffer(1.0, quad_segs=360)
    ellipse = shapely.affinity.scale(circle, radius_x, radius_y)
    return ellipse


def get_image(number: int, labeled: bool = False):
    """
    Get image (with annotated circle or not) from data directory

    Args:
        number (int): Image number
        labeled (bool, optional): image with circle or not. Defaults to False.
    """
    if number < 10:
        image_dir = DATA_DIR / f"00{number}"
    else:
        image_dir = DATA_DIR / f"0{number}"

    if labeled:
        image_path = image_dir / "image-labeled.png"
    else:
        image_path = image_dir / "image.png"

    return cv2.imread(image_path)


def get_image_ellipse(
    number: int, return_type: Literal["dict", "tuple", "ellipse"]
):
    """
    Get labeled ellipse for image
    """
    if number < 10:
        image_dir = DATA_DIR / f"00{number}"
    else:
        image_dir = DATA_DIR / f"0{number}"

    label_path = image_dir / "label.json"
    label = load_json(label_path)["image"]
    
    if return_type == "dict":
        return label
    
    x, y = label["x"], label["y"]
    rx, ry = label["radius_x"], label["radius_y"]

    if return_type == "tuple":
        return x, y, rx, ry
    
    if return_type == "ellipse":
        return get_ellipse(x, y, rx, ry)
    
    raise ValueError(
        f"Unsupported `return_type`: {0}".format(return_type)
    )


def draw_image(ax, image, off_axis=True):
    """
    Draw (plot) image
    """
    if image.ndim == 2:
        image = np.expand_dims(image, -1)
        image = np.repeat(image, repeats=3, axis=2)

    if off_axis:
        ax.axis("off")
    
    ax.imshow(image)


def draw_circle(ax, x, y, r, **kwargs):
    """
    Draw (plot) circle with provided parameters
    """
    circle = Circle(xy=(x, y), radius=r, **kwargs)
    ax.add_patch(circle)


def draw_ellipse(ax, x, y, rx, ry, angle=0, **kwargs):
    """
    Draw (plot) ellipse with provided parameters
    """
    ellipse = Ellipse(
        xy=(x, y), width=2 * rx, height=2 * ry, angle=angle, **kwargs
    )
    ax.add_patch(ellipse)
