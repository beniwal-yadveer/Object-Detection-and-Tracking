import cv2
import time
from ultralytics import YOLO
from tracker import ObjectTracker

# Configuration Parameters
MODEL_NAME = "yolov8n.pt"         
VIDEO_PATH = "data/sample.mp4"    
CONFIDENCE_THRESHOLD = 0.4        
TRACKED_CLASSES = [0, 2]          

def main():
    print(f"[INFO] Loading YOLOv8 model: {MODEL_NAME}...")
    detector = YOLO(MODEL_NAME)
    tracker = ObjectTracker(max_age=30, n_init=3)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30

    output_path = "output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    print(f"[INFO] Output video writer configured: {output_path} ({width}x{height} @ {fps} FPS)")

    print("[INFO] Starting tracking loop. Press 'q' to quit.")
    
    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Video stream ended or failed to read frame.")
            break

        results = detector(frame, verbose=False)[0]
        detections = []

        for r in results.boxes.data.tolist():
            xmin, ymin, xmax, ymax, confidence, class_id = r
            class_id = int(class_id)

            if confidence >= CONFIDENCE_THRESHOLD and class_id in TRACKED_CLASSES:
                detections.append([[int(xmin), int(ymin), int(xmax), int(ymax)], confidence, class_id])

        tracks = tracker.update(detections, frame)

        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            class_id = track.get_class()
            ltrb = track.to_ltrb() 
            xmin, ymin, xmax, ymax = map(int, ltrb)

            color = (0, 255, 0)  
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            
            label = f"ID {track_id} (Class {class_id})"
            cv2.putText(frame, label, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        processing_time = time.time() - start_time
        fps_text = f"FPS: {1.0 / processing_time:.1f}"
        cv2.putText(frame, fps_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        out.write(frame)
        cv2.imshow("YOLOv8 + Deep SORT Real-time Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("[INFO] Process complete. Output video closed safely.")

if __name__ == "__main__":
    main()