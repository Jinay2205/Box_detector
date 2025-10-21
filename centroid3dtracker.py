from os import pread
import numpy as np
import math
from collections import OrderedDict
import numpy as np
from scipy.spatial import distance


class Track:
    """
    Track containing attributes to track various objects.

    Args:
        frame_id (int): Camera frame id.
        track_id (int): Track Id
        bbox (numpy.ndarray): Bounding box pixel coordinates as (xmin, ymin, width, height) of the track.
        detection_confidence (float): Detection confidence of the object (probability).
        class_id (str or int): Class label id.
        lost (int): Number of times the object or track was not tracked by tracker in consecutive frames.
        iou_score (float): Intersection over union score.
        data_output_format (str): Output format for data in tracker.
            Options include ``['mot_challenge', 'visdrone_challenge']``. Default is ``mot_challenge``.
        kwargs (dict): Additional key word arguments.

    """

    count = 0

    metadata = dict(
        data_output_formats=['mot_challenge', 'visdrone_challenge']
    )

    def __init__(
        self,
        track_id,
        frame_id,
        bbox,
        detection_confidence,
        class_id=None,
        lost=0,
        iou_score=0.,
        data_output_format='mot_challenge',
        img_width_1 = 0,
        img_height_1 = 0,
        head_model = True,
        **kwargs
    ):
        assert data_output_format in Track.metadata['data_output_formats']
        Track.count += 1
        self.id = track_id

        self.detection_confidence_max = 0.
        self.lost = 0
        self.age = 0
        self.img_width_1 = img_width_1
        self.img_height_1 = img_height_1
        self.head_model = head_model

        self.update(frame_id, bbox, detection_confidence, class_id=class_id, lost=lost, iou_score=iou_score, **kwargs)

        if data_output_format == 'mot_challenge':
            self.output = self.get_mot_challenge_format
        elif data_output_format == 'visdrone_challenge':
            self.output = self.get_vis_drone_format
        else:
            raise NotImplementedError

    def update(self, frame_id, bbox, detection_confidence, class_id=None, lost=0, iou_score=0., **kwargs):
        """
        Update the track.

        Args:
            frame_id (int): Camera frame id.
            bbox (numpy.ndarray): Bounding box pixel coordinates as (xmin, ymin, width, height) of the track.
            detection_confidence (float): Detection confidence of the object (probability).
            class_id (int or str): Class label id.
            lost (int): Number of times the object or track was not tracked by tracker in consecutive frames.
            iou_score (float): Intersection over union score.
            kwargs (dict): Additional key word arguments.
        """
        self.class_id = class_id
        self.bbox = np.array(bbox)
        self.detection_confidence = detection_confidence
        self.frame_id = frame_id
        self.iou_score = iou_score

        if lost == 0:
            self.lost = 0
        else:
            self.lost += lost

        for k, v in kwargs.items():
            setattr(self, k, v)

        self.detection_confidence_max = max(self.detection_confidence_max, detection_confidence)

        self.age += 1

    @property
    def centroid(self):
        """
        Return the centroid of the bounding box.

        Returns:
            numpy.ndarray: Centroid (x, y, area, distance) of bounding box.
            area: It's a area of each object
            distance: digonal distance of each object

        """

        # Digonal distance formula
        width = self.bbox[2]
        height = self.bbox[3]
        xmin = self.bbox[0]
        ymin = self.bbox[1]
        xmax = xmin+width
        ymax = ymin+height

        x_3, y_3 = xmin, ymin - (height / 7)  # top left of the triangle
        # assumption: camera is rasied above the ground so considering 90% of the height of the image height
        x_1, y_1 = self.img_width_1 / 2, 0.9 * self.img_height_1  # bottom of the triangle
        x_2, y_2 = xmax, ymax - (height / 7)  # top right of the triangle

        # find the angle between bottom and right point
        angle_x1_x2 = math.degrees(math.atan2(x_1 - x_2, y_1 - y_2))
        # find the angle between bottom and left point
        angle_x1_x3 = math.degrees(math.atan2(x_1 - x_3, y_1 - y_3))

        angle_right = 90 + angle_x1_x2
        angle_left = 90 - angle_x1_x3

        # total angle of view for the object from bottom center point of the image.
        total_angle = angle_right + angle_left

        # object area
        object_area = width*height

        distance_ = (object_area * (1 / total_angle) * 57)
        
        if self.head_model == True:
            # print("head_model1",self.head_model)
            return np.array((self.bbox[0]+0.5*self.bbox[2], self.bbox[1]+0.5*self.bbox[3], width*height*0.01, distance_**0.5)) 
        else:
            # print("head_model1",self.head_model)
            return np.array((self.bbox[0]+0.5*self.bbox[2], self.bbox[1]+0.5*self.bbox[3])) 

    def get_mot_challenge_format(self):
        """
        Get the tracker data in MOT challenge format as a tuple of elements containing
        `(frame, id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z)`

        References:
            - Website : https://motchallenge.net/

        Returns:
            tuple: Tuple of 10 elements representing `(frame, id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z)`.

        """
        mot_tuple = (
            self.frame_id, self.id, self.bbox[0], self.bbox[1], self.bbox[2], self.bbox[3], self.detection_confidence,
            -1, -1, -1
        )
        return mot_tuple

    def get_vis_drone_format(self):
        """
        Track data output in VISDRONE Challenge format with tuple as
        `(frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height, score, object_category,
        truncation, occlusion)`.

        References:
            - Website : http://aiskyeye.com/
            - Paper : https://arxiv.org/abs/2001.06303
            - GitHub : https://github.com/VisDrone/VisDrone2018-MOT-toolkit
            - GitHub : https://github.com/VisDrone/

        Returns:
            tuple: Tuple containing the elements as `(frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height,
            score, object_category, truncation, occlusion)`.
        """
        mot_tuple = (
            self.frame_id, self.id, self.bbox[0], self.bbox[1], self.bbox[2], self.bbox[3],
            self.detection_confidence, self.class_id, -1, -1
        )
        return mot_tuple

    def predict(self):
        """
        Implement to prediction the next estimate of track.
        """
        raise NotImplemented

    @staticmethod
    def print_all_track_output_formats():
        print(Track.metadata['data_output_formats'])



class Tracker:
    """
    Greedy Tracker with tracking based on ``centroid`` location of the bounding box of the object.
    This tracker is also referred as ``CentroidTracker`` in this repository.

    Args:
        max_lost (int): Maximum number of consecutive frames object was not detected.
        tracker_output_format (str): Output format of the tracker.
    """

    def __init__(self, max_lost=5,max_dist=100, tracker_output_format='mot_challenge', last_tracker_id = 0, head_model=True):
        self.next_track_id = last_tracker_id
        self.tracks = OrderedDict()
        self.max_lost = max_lost
        self.max_dist = max_dist
        self.frame_count = 0
        self.tracker_output_format = tracker_output_format
        self.startTime = dict()
        self.reference = dict()
        self.coordsTracker = dict()
        self.listOfStaticIds = []
        self.listOfDynamicIds = []
        self.head_model = head_model

    def _add_track(self, frame_id, bbox, detection_confidence, class_id,img_width_1, img_height_1,  **kwargs):
        """
        Add a newly detected object to the queue.

        Args:
            frame_id (int): Camera frame id.
            bbox (numpy.ndarray): Bounding box pixel coordinates as (xmin, ymin, xmax, ymax) of the track.
            detection_confidence (float): Detection confidence of the object (probability).
            class_id (str or int): Class label id.
            kwargs (dict): Additional key word arguments.
        """

        self.tracks[self.next_track_id] = Track(
            self.next_track_id, frame_id, bbox, detection_confidence, class_id=class_id,img_width_1=img_width_1, img_height_1=img_height_1,
            data_output_format=self.tracker_output_format, head_model=self.head_model,
            **kwargs
        )
        self.next_track_id += 1

    def get_centroid(self, bboxes, img_width_0, img_height_0):
        """
        Calculate centroids for multiple bounding boxes.

        Args:
            bboxes (numpy.ndarray): Array of shape `(n, 4)` or of shape `(4,)` where
                each row contains `(xmin, ymin, width, height)`.

        Returns:
            numpy.ndarray: Centroid (x, y, area, distance) of bounding box.
            area: It's a area of each object
            distance: digonal distance of each object

        """

        one_bbox = False
        if len(bboxes.shape) == 1:
            one_bbox = True
            bboxes = bboxes[None, :]

        xmin = bboxes[:, 0]
        ymin = bboxes[:, 1]
        w, h = bboxes[:, 2], bboxes[:, 3]

        xmax = xmin + w
        ymax = ymin + h

        xc = xmin + 0.5*w
        yc = ymin + 0.5*h

        #Digonal distance formula

        x_3, y_3 = xmin, ymin - (h / 7)  # top left of the triangle
        
        # assumption: camera is rasied above the ground so considering 90% of the height of the image height
        x_1, y_1 = img_width_0 / 2, 0.9 * img_height_0  # bottom of the triangle
        x_2, y_2 = xmax, ymax - (h / 7)  # top right of the triangle

        angle_right = []
        for (i, j) in zip(list(x_2), list(y_2)):
            # find the angle between bottom and right point
            angle_x1_x2 = math.degrees(math.atan2(x_1 - i, y_1 - j))
            angle_right.append(90+angle_x1_x2)

        angle_left = []
        for (k,l) in zip(list(x_3), list(y_3)):
            # find the angle between bottom and left point
            angle_x1_x3 = math.degrees(math.atan2(x_1 - k, y_1 - l))
            angle_left.append(90-angle_x1_x3)

        # total angle of view for the object from bottom center point of the image.
        total_angle = np.array(angle_right).reshape(len(angle_right),1) + np.array(angle_left).reshape(len(angle_left), 1)

        # object area
        object_area = w*h

        object_area = object_area.reshape(object_area.shape[0], 1)

        distance_ = (object_area * (1 / total_angle) * 57)

        if self.head_model == True:
            # print("head_model2",self.head_model)
            x = np.hstack([xc[:, None], yc[:, None], w[:, None]*h[:, None]*0.01, distance_**0.5])  
        else:
            # print("head_model2",self.head_model)
            x = np.hstack([xc[:, None], yc[:, None]])  

        if one_bbox:
            x = x.flatten()
        return x


    def _remove_track(self, track_id):
        """
        Remove tracker data after object is lost.

        Args:
            track_id (int): track_id of the track lost while tracking.
        """

        del self.tracks[track_id]

    def _update_track(self, track_id, frame_id, bbox, detection_confidence, class_id, lost=0, iou_score=0., **kwargs):
        """
        Update track state.

        Args:
            track_id (int): ID of the track.
            frame_id (int): Frame count.
            bbox (numpy.ndarray or list): Bounding box coordinates as `(xmin, ymin, width, height)`.
            detection_confidence (float): Detection confidence (a.k.a. detection probability).
            class_id (int): ID of the class (aka label) of the object being tracked.
            lost (int): Number of frames the object was lost while tracking.
            iou_score (float): Intersection over union.
            kwargs (dict): Additional keyword arguments.
        """

        self.tracks[track_id].update(
            frame_id, bbox, detection_confidence, class_id=class_id, lost=lost, iou_score=iou_score, **kwargs
        )

    @staticmethod
    def _get_tracks(tracks):
        """
        Output the information of tracks.

        Args:
            tracks (OrderedDict): Tracks dictionary with (key, value) as (track_id, corresponding `Track` objects).

        Returns:
            list: List of tracks being currently tracked by the tracker.
        """

        outputs = []
        for trackid, track in tracks.items():
            if not track.lost:
                outputs.append(track.output())
        return outputs

    @staticmethod
    def preprocess_input(bboxes, class_ids, detection_scores, img_width, img_height):
        """
        Preprocess the input data.

        Args:
            bboxes (list or numpy.ndarray): Array of bounding boxes with each bbox as a tuple containing `(xmin, ymin, width, height)`.
            class_ids (list or numpy.ndarray): Array of Class ID or label ID.
            detection_scores (list or numpy.ndarray): Array of detection scores (a.k.a. detection probabilities).

        Returns:
            detections (list[Tuple]): Data for detections as list of tuples containing `(bbox, class_id, detection_score)`.
        """

        # Convert bboxes, class_ids, and detection_scores to lists if they are not already
        new_bboxes = [bbox.tolist() for bbox in bboxes]  # Convert each bbox array to list
        new_class_ids = [int(class_id) for class_id in class_ids]  # Ensure class_ids are integers
        new_detection_scores = [float(score) for score in detection_scores]  # Ensure scores are floats
    
        # Ensure img_width and img_height are arrays
        img_width_array = np.array(img_width)
        img_height_array = np.array(img_height)
    
        # Debug prints to ensure types and shapes are as expected
        print(f"new_bboxes: {new_bboxes}")
        print(f"new_class_ids: {new_class_ids}")
        print(f"new_detection_scores: {new_detection_scores}")
        print(f"img_width_array: {img_width_array}")
        print(f"img_height_array: {img_height_array}")
    
        # Zip all inputs together
        new_detections = list(zip(new_bboxes, new_class_ids, new_detection_scores, [img_width_array]*len(new_bboxes), [img_height_array]*len(new_bboxes)))
    
        return new_detections

    def update(self, bboxes, detection_scores, class_ids, img_width, img_height, frameTime, removeStatic=False):


        bboxes = np.asarray(bboxes)
        
        """
        Update the tracker based on the new bounding boxes.

        Args:
            bboxes (numpy.ndarray or list): List of bounding boxes detected in the current frame. Each element of the list represent
                coordinates of bounding box as tuple `(top-left-x, top-left-y, width, height)`.
            detection_scores(numpy.ndarray or list): List of detection scores (probability) of each detected object.
            class_ids (numpy.ndarray or list): List of class_ids (int) corresponding to labels of the detected object. Default is `None`.

        Returns:
            list: List of tracks being currently tracked by the tracker. Each track is represented by the tuple with elements `(frame_id, track_id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z)`.
        """

        self.frame_count += 1
        
        
        if len(bboxes) == 0:
            lost_ids = list(self.tracks.keys())

            for track_id in lost_ids:
                self.tracks[track_id].lost += 1
                if self.tracks[track_id].lost > self.max_lost:
                    self._remove_track(track_id)

            outputs = self._get_tracks(self.tracks)
            return outputs
        detection_scores = np.asarray(detection_scores)
        class_ids = np.asarray(class_ids)
        img_width_array = np.asarray(img_width)
        img_height_array = np.asarray(img_height)

        img_width_0 = img_width
        img_height_0 = img_height
        detections = Tracker.preprocess_input(bboxes, class_ids, detection_scores, img_width_array, img_height_array)
        track_ids = list(self.tracks.keys())

        updated_tracks, updated_detections = [], []

        if len(track_ids):
            track_centroids = np.array([self.tracks[tid].centroid for tid in track_ids])
            detection_centroids = self.get_centroid(np.asarray(bboxes), img_width_0, img_height_0)


            centroid_distances = distance.cdist(track_centroids, detection_centroids)


            track_indices = np.amin(centroid_distances, axis=1).argsort()

            for idx in track_indices:
                track_id = track_ids[idx]
                remaining_detections = [
                    (i, d) for (i, d) in enumerate(centroid_distances[idx, :]) if i not in updated_detections]
                try:
                        
                    if len(remaining_detections):
                        detection_idx, detection_distance = min(remaining_detections, key=lambda x: x[1])

                        if detection_distance>=self.max_dist:
                            self.tracks[track_id].lost += 1
                            if self.tracks[track_id].lost > self.max_lost:
                                self._remove_track(track_id)
                        else:
                            bbox, class_id, confidence, img_width_array, img_height_array = detections[detection_idx]
                            self._update_track(track_id, self.frame_count, bbox, confidence, class_id=class_id)
                            updated_detections.append(detection_idx)
                            updated_tracks.append(track_id)
                    if len(updated_tracks) == 0 or track_id is not updated_tracks[-1]:
                        self.tracks[track_id].lost += 1
                        if self.tracks[track_id].lost > self.max_lost:
                            self._remove_track(track_id)
                except Exception as error:
                    pass
        for i, (bbox, class_id, confidence, img_width_array, img_height_array) in enumerate(detections):
            if i not in updated_detections:
                self._add_track(self.frame_count, bbox, confidence, class_id=class_id, img_width_1 = img_width_array, img_height_1=img_height_array)

        outputs = self._get_tracks(self.tracks)
        newOutputs = []
        for i in outputs:
            cX = (i[2]+i[4])/2
            cY = (i[3]+i[5])/2
            if i[1] not in self.startTime:
                self.startTime[i[1]] = frameTime
                self.reference[i[1]] = [cX, cY]
                self.coordsTracker[i[1]] = []
            duration = frameTime - self.startTime[i[1]]
            # if duration <= 9000 : 
            
            if removeStatic == False:
                if i[1] not in self.listOfDynamicIds:
                    self.listOfDynamicIds.append(i[1])
                
            if i[1] not in self.listOfDynamicIds:
                self.coordsTracker[i[1]].append([cX, cY])
                if duration > 9000:
                    xs = [coords[0] for coords in self.coordsTracker[i[1]]]
                    ys = [coords[1] for coords in self.coordsTracker[i[1]]]
                    if len(xs)>0 and len(ys)>0:
                        x_avg = sum(xs)/len(xs)
                        y_avg = sum(ys)/len(ys)
                        
                        avg_coord = (((x_avg ** 2) + (y_avg ** 2)) ** 0.5)
                        real_coord = (((self.reference[i[1]][0] ** 2) + (self.reference[i[1]][1] ** 2)) ** 0.5)
                        # print("from 3dTracker real_coord, avg_coord",i[1], real_coord, avg_coord,real_coord - avg_coord, flush = True) 
                        threshold = 2
                        if i[1] in self.listOfStaticIds:
                            threshold = 5
                        if (-threshold < (real_coord - avg_coord) <threshold):
                            if i[1] not in self.listOfStaticIds:
                                self.listOfStaticIds.append(i[1])
                                # print("from 3dTracker Id appened to listOfStaticIds", i[1], flush = True)
                                # del self.startTime[i[1]]
                            self.reference[i[1]] = self.coordsTracker[i[1]].pop(0)
                                
                        else:
                            self.listOfDynamicIds.append(i[1])
                            # print("from 3dTracker Id appened to listOfDynamicIds", i[1], flush = True)
                            if i[1] in self.listOfStaticIds:
                                self.listOfStaticIds.remove(i[1])
                                # print("from 3dTracker Id removed from listOfStaticIds", i[1], flush = True)
                    
                    else:
                        if i[1] not in self.listOfStaticIds:
                            self.listOfStaticIds.append(i[1])
                            # print("from 3dTracker Id appened to listOfStaticIds", i[1], flush = True)
                            del self.startTime[i[1]]
    
            if i[1] not in self.listOfStaticIds:
                newOutputs.append(tuple(list(i)+[duration]))
        return newOutputs

    def trackerIdList(self):
        return list(self.tracks.keys())
