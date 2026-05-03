import cv2
import numpy as np

def filter_lane_points(lines, width):

    left_pts, right_pts = [], []

    if lines is None:
        return left_pts, right_pts

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x1 == x2: continue  # Ignore perfectly vertical lines

        slope = (y2 - y1) / (x2 - x1)

        # Filter out extreme slopes (horizontal-ish or vertical-ish)
        if abs(slope) < 0.5 or abs(slope) > 2.5:
            continue

        # Left lane: Negative slope, left half of screen
        if slope < 0 and x1 < width / 2 and x2 < width / 2:
            left_pts.extend([(x1, y1), (x2, y2)])

        # Right lane: Positive slope, right half of screen
        elif slope > 0 and x1 > width / 2 and x2 > width / 2:
            right_pts.extend([(x1, y1), (x2, y2)])

    return left_pts, right_pts


def fit_lane_line(pts, height):

    if len(pts) < 2:
        return None

    # Fit x = f(y) to avoid vertical line math errors
    poly = np.poly1d(np.polyfit([p[1] for p in pts], [p[0] for p in pts], 1))

    # Define the horizon limit (40% down from the top)
    horizon_y = int(height * 0.4)

    # Return the extrapolated coordinates (x_bottom, y_bottom, x_top, y_top)
    return (int(poly(height)), height, int(poly(horizon_y)), horizon_y)

def smooth_lane_line(current_marker, previous_marker, smooth=0.2):

    # 1. If the camera lost the line this frame, just keep using the old one
    if current_marker is None:
        return previous_marker

    # 2. If this is the very first frame, initialize the history
    if previous_marker is None:
        return current_marker

    # 3. Apply the EMA smoothing math
    smoothed_coords = []
    for new_val, old_val in zip(current_marker, previous_marker):
        blended_val = (smooth * new_val) + ((1 - smooth) * old_val)
        smoothed_coords.append(int(blended_val))

    return tuple(smoothed_coords)

def generate_region_of_interest(frame):

    height, width = frame.shape[:2]
    horizon_height = int(height * 0.40)
    vertices = np.array([[(0, height), (width, height), (int(width * 0.65), horizon_height), (int(width * 0.35), horizon_height)]], dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, vertices, 255)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    return cv2.bitwise_and(gray, gray, mask=mask)