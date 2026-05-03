import numpy as np
import cv2

def check_safety_state(lane_centre, bboxes, height):

    if lane_centre is None:
        return False, "CRUISE", (0, 255, 0), None

    # Virtual Box Configuration
    box_width, box_height, y_offset = 600, 400, 50
    bottom_y = height - y_offset

    top_y = bottom_y - box_height

    vehicle_left = lane_centre - (box_width // 2)
    vehicle_right = lane_centre + (box_width // 2)
    vehicle_center = lane_centre
    vehicle_box_coords = (vehicle_left, top_y, vehicle_right, bottom_y)

    for (x1, y1, x2, y2) in bboxes:
        obstacle_x_center = (x1 + x2) // 2
        obstacle_start_pixel = y2

        # If a tire is inside the box, return immediate danger state
        if vehicle_left <= obstacle_x_center <= vehicle_right and top_y <= obstacle_start_pixel <= bottom_y:
            if obstacle_x_center < vehicle_center - 40:
                return True, "OBSTACLE LEFT: STEER RIGHT", (0, 0, 255), vehicle_box_coords
            elif obstacle_x_center > vehicle_center + 40:
                return True, "OBSTACLE RIGHT: STEER LEFT", (0, 0, 255), vehicle_box_coords
            else:
                return True, "EMERGENCY STOP", (0, 0, 255), vehicle_box_coords

    return False, "CRUISE", (0, 255, 0), vehicle_box_coords

def check_navigation_state(left_line, right_line, width):

    if not left_line or not right_line:
        return "CRUISE (Searching Lanes)", (0, 255, 255)

    cam_center = width // 2
    dist_left = cam_center - left_line[0]
    dist_right = right_line[0] - cam_center
    deadzone = 25

    if dist_left < (dist_right - deadzone):
        return "LANE ASSIST: STEER RIGHT", (0, 165, 255)
    elif dist_right < (dist_left - deadzone):
        return "LANE ASSIST: STEER LEFT", (0, 165, 255)

    return "CRUISE (Centered)", (0, 255, 0)

def draw_on_frame(frame, action, action_color, left_line, right_line, bboxes, v_box_coords, fps):

    h, w = frame.shape[:2]

    # Draw Safety Box
    if v_box_coords:
        v_left, top_y, v_right, bottom_y = v_box_coords
        cv2.rectangle(frame, (v_left, top_y), (v_right, bottom_y), (0, 255, 255), 2)

    # Draw YOLO detections
    for (x1, y1, x2, y2) in bboxes:
        tire_x = (x1 + x2) // 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.circle(frame, (tire_x, y2), 6, (0, 0, 255), -1)

    # Draw Lane Lines
    if left_line:
        cv2.line(frame, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (255, 0, 0), 4)
    if right_line:
        cv2.line(frame, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (0, 0, 255), 4)

    # Draw Text
    cv2.putText(frame, f"STATE: {action}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, action_color, 3)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    return frame