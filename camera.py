from flask import Flask, request, jsonify, send_from_directory, Response
import cv2
import numpy as np
import random
app = Flask(__name__)

def detect_defect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Edge detection
    edges = cv2.Canny(gray, 100, 200)
    edge_count = np.sum(edges > 0)

    # Blur for noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Threshold for dark spots (dent-like)
    _, thresh = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)
    dark_pixels = np.sum(thresh > 0)

    # Detect lines (scratch/crack)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                            minLineLength=50, maxLineGap=10)

    line_count = 0 if lines is None else len(lines)

    # Decision logic 
    if line_count > 15:
        result = "Crack"
        confidence = min(95, 70 + line_count)

    elif line_count > 5:
        result = "Scratch"
        confidence = min(90, 60 + line_count)

    elif dark_pixels > 3000:
        result = "Dent"
        confidence = min(85, 60 + dark_pixels // 1000)

    else:
        result = "No Defect"
        confidence = 90

    return result, confidence


def start_camera():
    cap = cv2.VideoCapture(0)

    last_result = ""
    last_confidence = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()

        # Draw scan box
        h, w = frame.shape[:2]
        x1, y1 = int(w*0.3), int(h*0.3)
        x2, y2 = int(w*0.7), int(h*0.7)

        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        # Instructions
        cv2.putText(display_frame, "Press 'S' to scan | 'Q' to quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            cv2.putText(display_frame, "Scanning...",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 255), 2)
            cv2.imshow("Real-Time Defect Detection", display_frame)
            cv2.waitKey(500)

            roi = frame[y1:y2, x1:x2]
            last_result, last_confidence = detect_defect(roi)

        if last_result != "":
            cv2.putText(display_frame, f"{last_result} ({last_confidence}%)",
                        (10, 110), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

        if key == ord('q'):
            break

        cv2.imshow("Real-Time Defect Detection", display_frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_camera()