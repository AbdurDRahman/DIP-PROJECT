import cv2
import numpy as np
import threading
import queue
from ultralytics import YOLO
import time
from CPU import *
from main_thread_functions import *


q_frame_cpu = queue.Queue(maxsize=2)
q_frame_gpu = queue.Queue(maxsize=2)
q_res_cpu = queue.Queue(maxsize=2)
q_res_gpu = queue.Queue(maxsize=2)



def cpu_worker():
    prev_left = None
    prev_right = None
    smooth = 0.2

    while True:
        frame = q_frame_cpu.get()

        if frame is None: break

        height, width = frame.shape[:2]
        roi = generate_region_of_interest(frame)
        edges = cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 30, minLineLength=40, maxLineGap=100)

        left_pts, right_pts = filter_lane_points(lines, width)

        current_left_marker, current_right_marker = fit_lane_line(left_pts , height), fit_lane_line(right_pts , height)

        prev_left = smooth_lane_line(current_left_marker, prev_left, smooth=0.2)
        prev_right = smooth_lane_line(current_right_marker, prev_right, smooth=0.2)

        lane_centre = None

        if prev_left and prev_right:
            lane_centre = (prev_left[0] + prev_right[0]) // 2

        elif prev_left:
            lane_centre = prev_left[0] + 100

        elif prev_right:
            lane_centre = prev_right[0] - 100

        q_res_cpu.put((lane_centre, prev_left, prev_right))


def gpu_worker():
    model = YOLO("yolov8n.engine", task="detect")
    while True:
        frame = q_frame_gpu.get()
        if frame is None: break

        results = model(frame, verbose=False)
        bboxes = [tuple(map(int, box.xyxy[0])) for box in results[0].boxes]
        q_res_gpu.put(bboxes)


#  MAIN THREAD: DECISION FUSION

threading.Thread(target=cpu_worker, daemon=True).start()
threading.Thread(target=gpu_worker, daemon=True).start()

# cap = cv2.VideoCapture("Videos/PXL_20250325_043754655.TS.mp4")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Virtual Box Configuration
BOX_W, BOX_H, Y_OFFSET = 200, 200 , 50

prev_time = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    h, w = frame.shape[:2]

    # 1. Dispatch
    q_frame_cpu.put(frame)
    q_frame_gpu.put(frame)

    # 2. Synchronize
    lane_centre, left_line, right_line = q_res_cpu.get()
    bboxes = q_res_gpu.get()
    display_frame = frame.copy()

    # First priority: Safety
    collision_detected, action, action_color, v_box_coords = check_safety_state(lane_centre, bboxes, h)

    # Second priority: Navigation (Only if safe)
    if not collision_detected:
        action, action_color = check_navigation_state(left_line, right_line, w)

    # 4. FPS Calculation
    current_time = time.time()
    fps = 1.0 / (current_time - prev_time) if current_time - prev_time > 0 else 0.0
    prev_time = current_time

    # 5. Visualization
    display_frame = draw_on_frame(display_frame, action, action_color, left_line, right_line, bboxes, v_box_coords, fps)

    cv2.imshow("Autonomous Fusion", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break


q_frame_cpu.put(None)
q_frame_gpu.put(None)
cap.release()
cv2.destroyAllWindows()