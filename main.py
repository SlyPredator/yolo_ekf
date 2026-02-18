import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment

class SimpleEKF:
    def __init__(self, dt=1/30):
        self.x = np.zeros((6, 1))
        self.dt = dt
        self.F = np.array([
            [1, 0, dt, 0,  0, 0], [0, 1, 0,  dt, 0, 0],
            [0, 0, 1,  0,  0, 0], [0, 0, 0,  1,  0, 0],
            [0, 0, 0,  0,  1, 0], [0, 0, 0,  0,  0, 1]
        ])
        self.H = np.array([
            [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]
        ])
        self.P = np.eye(6) * 500
        self.R = np.eye(4) * 5
        self.Q = np.eye(6) * 0.1

        self.age = 0
        self.hits = 0
        self.time_since_update = 0

    def predict(self):
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.x

    def update(self, measurement):
        self.time_since_update = 0
        self.hits += 1
        z = np.array(measurement).reshape(4, 1)
        y = z - np.dot(self.H, self.x)
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        self.x = self.x + np.dot(K, y)
        self.P = (np.eye(6) - np.dot(K, self.H)) @ self.P

def get_iou(boxA, boxB):
    def to_coords(b):
        return [float(b[0]-b[2]/2), float(b[1]-b[3]/2), float(b[0]+b[2]/2), float(b[1]+b[3]/2)]
    a, b = to_coords(boxA), to_coords(boxB)
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2]-a[0])*(a[3]-a[1])
    areaB = (b[2]-b[0])*(b[3]-b[1])
    return float(interArea) / float(areaA + areaB - interArea + 1e-6)

def run_multi_tracker(video_path):
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(video_path)
    
    width, height = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter('multi_tracking_final.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    trackers = {}
    next_id = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        for t in trackers.values(): t.predict()
        
        results = model(frame, verbose=False)[0]
        detections = [box.xywh[0].cpu().numpy().flatten() for box in results.boxes if box.cls == 0]

        for det in detections:
            dx, dy, dw, dh = det
            cv2.rectangle(frame, (int(dx-dw/2), int(dy-dh/2)), (int(dx+dw/2), int(dy+dh/2)), (0, 255, 0), 1)

        t_ids = list(trackers.keys())
        if len(detections) > 0 and len(t_ids) > 0:
            cost_matrix = np.zeros((len(t_ids), len(detections)))
            for i, tid in enumerate(t_ids):
                pred = trackers[tid].x.flatten()
                for j, det in enumerate(detections):
                    cost_matrix[i, j] = 1.0 - get_iou([pred[0], pred[1], pred[4], pred[5]], det)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_indices = set()
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 0.7:
                    trackers[t_ids[r]].update(detections[c])
                    matched_indices.add(c)
            
            for j, det in enumerate(detections):
                if j not in matched_indices:
                    trackers[next_id] = SimpleEKF(1/fps)
                    trackers[next_id].x[:2], trackers[next_id].x[4:] = det[:2].reshape(2,1), det[2:].reshape(2,1)
                    next_id += 1
        elif len(detections) > 0:
            for det in detections:
                trackers[next_id] = SimpleEKF(1/fps)
                trackers[next_id].x[:2], trackers[next_id].x[4:] = det[:2].reshape(2,1), det[2:].reshape(2,1)
                next_id += 1

        to_delete = []
        for tid, t in trackers.items():
            if t.time_since_update > 30:
                to_delete.append(tid)
            elif t.hits >= 3: 
                x, y, _, _, w, h = t.x.flatten()
                cv2.rectangle(frame, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (255, 0, 0), 2)
                cv2.putText(frame, f"ID {tid}", (int(x-w/2), int(y-h/2)-10), 0, 0.6, (255, 0, 0), 2)
        
        for tid in to_delete: del trackers[tid]

        out.write(frame)
        cv2.imshow("Multi-Object EKF", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

run_multi_tracker("vid.mp4")