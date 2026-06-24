from ultralytics import YOLO
import supervision as sv
import pickle
import os
import sys
import cv2

from utils import get_bbox_width, get_center_of_bbox, read_video_batches

class Tracker:
    def __init__(self, model_path, conf=0.1, batch_size=20,
                 player_color=(255, 45, 85), referee_color=(255, 214, 10)):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        self.conf = conf
        self.batch_size = batch_size
        # Config supplies RGB; cv2 draws in BGR, so reverse once here.
        self.player_color = tuple(reversed(player_color))
        self.referee_color = tuple(reversed(referee_color))
    
    def draw_elipse(self, frame, bbox, color, trackId):
        
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)
        
        cv2.ellipse(
            frame,
            center=(x_center,y2),
            axes=(int(width), int(0.35*width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color = color,
            thickness=2,
            lineType=cv2.LINE_4
        )

        
        return frame
        
    def detect_frames(self, frames):
        detection = []
        for i  in range(0, len(frames), self.batch_size):
            detection_batch = self.model.predict(frames[i: i+self.batch_size], conf = self.conf)
            detection += detection_batch
        return detection
        
            

    def _append_frame_tracks(self, tracks, detection):
        """Track one frame's detection and append the result to `tracks`.

        ByteTrack is stateful, so detections must be fed in strict frame order. Shared
        by get_object_tracks (in-memory) and get_object_tracks_from_video (streaming).
        """
        cls_name = detection.names
        cls_name_inv = {v: k for k, v in cls_name.items()}

        detection_supervisoin = sv.Detections.from_ultralytics(detection)

        for obj_id, class_id in enumerate(detection_supervisoin.class_id):
            if cls_name[class_id] == 'goalkeeper':
                detection_supervisoin.class_id[obj_id] = cls_name_inv["player"]

        detection_with_tracks = self.tracker.update_with_detections(detection_supervisoin)

        players, referees, ball = {}, {}, {}
        for frame_detection in detection_with_tracks:
            bbox = frame_detection[0].tolist()
            class_id = frame_detection[3]
            track_id = frame_detection[4]

            if class_id == cls_name_inv["player"]:
                players[track_id] = {"bbox": bbox}
            elif class_id == cls_name_inv["referee"]:
                referees[track_id] = {"bbox": bbox}
            elif class_id == cls_name_inv["ball"]:
                ball = {"bbox": bbox}

        tracks["players"].append(players)
        tracks["referees"].append(referees)
        tracks["ball"].append(ball)

    def _save_stub(self, tracks, stub_path):
        if stub_path is not None:
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)

    def get_object_tracks(self, frames, read_from_stub = False, stub_path=None):

        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
            return tracks
        detections = self.detect_frames(frames)

        tracks = {
            "players": [],
            "referees":[],
            "ball":[]
        }

        for detection in detections:
            self._append_frame_tracks(tracks, detection)

        self._save_stub(tracks, stub_path)
        return tracks

    def get_object_tracks_from_video(self, video_path, read_from_stub=False, stub_path=None):
        """Stream the video in batches and build tracks without ever holding the whole
        clip in memory.

        Functionally equivalent to read_video(...) -> get_object_tracks(...), but peak
        memory is one batch of frames instead of every frame at once, so long clips no
        longer OOM. Detections are processed and discarded batch-by-batch.
        """
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                return pickle.load(f)

        tracks = {"players": [], "referees": [], "ball": []}

        for batch in read_video_batches(video_path, self.batch_size):
            detections = self.model.predict(batch, conf=self.conf)
            for detection in detections:
                self._append_frame_tracks(tracks, detection)
            processed = len(tracks["players"])
            if processed % (self.batch_size * 10) == 0:
                print(f"  tracked {processed} frames...")

        print(f"  tracked {len(tracks['players'])} frames total.")
        self._save_stub(tracks, stub_path)
        return tracks

    
    def draw_annotations(self, video_frames, tracks):
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            for track_id, player in player_dict.items():
                frame = self.draw_elipse(frame, player["bbox"], self.player_color, track_id)

            for track_id, referee in referee_dict.items():
                frame = self.draw_elipse(frame, referee["bbox"], self.referee_color, track_id)

            output_video_frames.append(frame)

        return output_video_frames
