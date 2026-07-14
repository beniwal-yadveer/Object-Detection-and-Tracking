from deep_sort_realtime.deepsort_tracker import DeepSort

class ObjectTracker:
    def __init__(self, max_age=30, n_init=3, nms_max_overlap=1.0, max_cosine_distance=0.2):
        
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=nms_max_overlap,
            max_cosine_distance=max_cosine_distance,
            embedder="mobilenet"  
        )

    def update(self, detections, frame):
       
        formatted_detections = []
        
        for bbox, confidence, class_id in detections:
            xmin, ymin, xmax, ymax = bbox
            width = xmax - xmin
            height = ymax - ymin
            
            formatted_detections.append(([xmin, ymin, width, height], confidence, str(class_id)))

        tracks = self.tracker.update_tracks(formatted_detections, frame=frame)
        return tracks