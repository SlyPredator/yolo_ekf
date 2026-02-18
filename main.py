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

def get_vectorized_iou(preds, dets):
    """
    preds: [M, 4] (x, y, w, h)
    dets:  [N, 4] (x, y, w, h)
    returns: [M, N] IoU matrix
    """
    p = np.stack([preds[:,0]-preds[:,2]/2, preds[:,1]-preds[:,3]/2, preds[:,0]+preds[:,2]/2, preds[:,1]+preds[:,3]/2], axis=-1)
    d = np.stack([dets[:,0]-dets[:,2]/2, dets[:,1]-dets[:,3]/2, dets[:,0]+dets[:,2]/2, dets[:,1]+dets[:,3]/2], axis=-1)

    xi1 = np.maximum(p[:, None, 0], d[None, :, 0])
    yi1 = np.maximum(p[:, None, 1], d[None, :, 1])
    xi2 = np.minimum(p[:, None, 2], d[None, :, 2])
    yi2 = np.minimum(p[:, None, 3], d[None, :, 3])
    
    inter = np.maximum(0, xi2 - xi1) * np.maximum(0, yi2 - yi1)
    
    area_p = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    area_d = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    union = area_p[:, None] + area_d[None, :] - inter
    
    return inter / (union + 1e-6)

def run_multi_tracker(video_path, max_tracks=10):
    # model = YOLO("yolov8n.pt")
    # model.export(format="openvino", imgsz=320)
    model = YOLO("yolov8n_openvino_model/", task="detect")
    cap = cv2.VideoCapture(video_path)

    
    width, height = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS)
    exp_vid = 'multi_tracking_final.mp4'
    out = cv2.VideoWriter(exp_vid, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    trackers = {}
    next_id = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        for t in trackers.values(): t.predict()

        results = model(frame, imgsz=320, verbose=False)[0]
        detections = [box.xywh[0].cpu().numpy().flatten() for box in results.boxes if box.cls == 0]
        detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))

        for det in detections:
            dx, dy, dw, dh = det
            cv2.rectangle(frame, (int(dx-dw/2), int(dy-dh/2)), (int(dx+dw/2), int(dy+dh/2)), (0, 255, 0), 1)

        t_ids = list(trackers.keys())
        if len(detections) > 0 and len(t_ids) > 0:
            preds = np.array([[t.x[0,0], t.x[1,0], t.x[4,0], t.x[5,0]] for t in trackers.values()])
            cost_matrix = 1.0 - get_vectorized_iou(preds, detections)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_indices = set()
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 0.7:
                    trackers[t_ids[r]].update(detections[c])
                    matched_indices.add(c)

            for j, det in enumerate(detections):
                if j not in matched_indices and len(trackers) < max_tracks:
                    trackers[next_id] = SimpleEKF(1/fps)
                    trackers[next_id].x[:2], trackers[next_id].x[4:] = det[:2].reshape(2,1), det[2:].reshape(2,1)
                    next_id += 1
        elif len(detections) > 0:
            for det in detections:
                if len(trackers) < max_tracks:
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
        # cv2.imshow("Multi-Object EKF", frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    out.release()
    print(f"Processing done! Exported to {exp_vid}")
    # cv2.destroyAllWindows()

run_multi_tracker("vid.mp4", max_tracks=5)