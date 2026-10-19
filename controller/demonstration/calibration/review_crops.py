"""Create pixel-coordinate review crops without changing calibration.

Coordinates in the grid are original full-resolution pixels. This helper only
creates diagnostic images; it does not change any annotation or source image.
"""

from pathlib import Path

import cv2


def crop(image: Path, output: Path, box: list[int]) -> None:
    """Save a review crop labelled in original image coordinates."""
    if output.exists():
        raise FileExistsError(output)
    frame = cv2.imread(str(image))
    if frame is None:
        raise ValueError(f"Cannot read {image}")
    x, y, width, height = box
    if min(x, y) < 0 or min(width, height) <= 0 or x+width > frame.shape[1] or y+height > frame.shape[0]:
        raise ValueError("Crop must stay inside the source image")
    crop = frame[y:y+height, x:x+width].copy()
    for column in range((x // 100 + 1) * 100, x+width, 100):
        cv2.line(crop, (column-x, 0), (column-x, height-1), (100, 100, 100), 1)
        cv2.putText(crop, str(column), (column-x+2, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
    for row in range((y // 100 + 1) * 100, y+height, 100):
        cv2.line(crop, (0, row-y), (width-1, row-y), (100, 100, 100), 1)
        cv2.putText(crop, str(row), (2, row-y-3), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), crop):
        raise OSError(output)
