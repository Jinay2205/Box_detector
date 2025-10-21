from centroid3dtracker import Tracker

tracker3D = Tracker(max_lost=20,max_dist=140, tracker_output_format='mot_challenge',last_tracker_id=0, head_model = False)
for obj in json_msg.get('objects', []):
    bbox = [int(obj["x"]), int(obj["y"]), int(obj["w"]), int(obj["h"])],
    rects.append(bbox)
    class_id.append(0)
    image_width.append(imgWidth)
    image_height.append(imgHeight)
    confidence.append(obj["detection"]["confidence"])

tracks = tracker3D.update(rects, confidence, class_id, image_width, image_height, time.time(), removeStatic = True)

for frame_cnt, objectId, x_min, y_min, objectwidth, objectheight,_,_ ,_ ,_ ,_ in tracks:
        pass
