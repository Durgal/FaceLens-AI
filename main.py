

from imageai.Detection import ObjectDetection                       # object detection
from transformers import DPTFeatureExtractor, DPTForDepthEstimation # depth estimation
from PIL import Image
import torch
import numpy as np
import requests
import json

# facial recognition
from deepface import DeepFace
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.image as mpimg
import os
import cv2

import sys
import timeit

#start = timeit.default_timer()


IMAGE = "res/input/people.jpg"

# OBJECT DETECTION
def object_detection(input_image):
    detector = ObjectDetection()

    detector.setModelTypeAsRetinaNet()
    detector.setModelPath("res/models/retina.pth")

    #detector.setModelTypeAsYOLOv3()
    #detector.setModelPath("res/models/yolov3.pt")

    #detector.setModelTypeAsTinyYOLOv3()
    #detector.setModelPath("res/models/tiny-yolov3.pt")

    detector.loadModel()

    detections = detector.detectObjectsFromImage(input_image=input_image, output_image_path="res/output.jpg", minimum_percentage_probability=30)

    print(json.dumps(detections,sort_keys=True, indent=4))

    return detections


# OBJECT DEPTH ESTIMATION
def depth_extrator(input_image):
    feature_extractor = DPTFeatureExtractor.from_pretrained("Intel/dpt-large")
    model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large")

    image = Image.open(input_image)

    pixel_values = feature_extractor(image, return_tensors="pt").pixel_values

    with torch.no_grad():
      outputs = model(pixel_values)
      predicted_depth = outputs.predicted_depth

    # interpolate to original size
    prediction = torch.nn.functional.interpolate(
                        predicted_depth.unsqueeze(1),
                        size=image.size[::-1],
                        mode="bicubic",
                        align_corners=False,
                  ).squeeze()
    output = prediction.cpu().numpy()
    formatted = (output * 255 / np.max(output)).astype('uint8')
    depth = Image.fromarray(formatted)

    output = "res/depth.jpg"

    depth.save(output)

    return output


# FACIAL EXPRESSION DETECTION
def facial_expression_extractor(input_image):
    img = cv2.imread(input_image)
    result = DeepFace.analyze(img, actions=['emotion'])
    print(result)


# GET LIST OF HUMAN FACE LOCATIONS
def get_closest_human(detections, depth_image, w_area=0.5, w_brightness=0.5):
    face_boxes = [det["box_points"] for det in detections if det["name"] in ["person", "face"]]
    grayscale_img = cv2.imread(depth_image, cv2.IMREAD_GRAYSCALE)

    if len(face_boxes) == 0:
        return None

    H,W = grayscale_img.shape

    depth_normal = grayscale_img.astype(np.float32)
    if depth_normal.max() > 1.0:
        depth_normal /= 255.0

    output = None
    best = -1

    for (x1, y1, x2, y2) in face_boxes:
        # clip coords to image bounds
        x1,y1 = max(0,x1), max(0,y1)
        x2,y2 = min(W-1,x2), min(H-1,y2)

        if x2 <= x1 or y2 <= y1:
            continue

        # crop depth region for this face
        face_region = depth_normal[y1:y2, x1:x2]
        if face_region.size == 0:
            continue

        # compute matrics
        area = (x2 - x1) * (y2 - y1)
        avg_brightness = float(np.mean(face_region))

        # normalize area relative to image size
        norm_area = area / float(W*H)

        # compute score
        score = w_area * norm_area + w_brightness * avg_brightness

        if score > best:
            cx = (x1+x2)/2.0
            cy = (y1+y2)/2.0
            best = score
            output = {
                'box': (x1,y1,x2,y2),
                'centroid': (int(cx),int(cy)),
                'area': area,
                'avg_brightness': avg_brightness,
                'score': score
            }

    return output


# DEBUG : draw box around a face
def draw_face_box(image, face_info, color=(0,255,0), thickness=2):
    image = cv2.imread(image, cv2.IMREAD_UNCHANGED)
    if face_info is None:
        return image

    x1,y1,x2,y2 = face_info['box']
    return cv2.rectangle(image.copy(), (x1,y1), (x2,y2), color, thickness)


# DEBUG : draw centroid of a face
def draw_face_centroid(image, face_info, color=(0,0,255), radius=5, thickness=-1):
    if face_info is None:
        return image

    cx,cy = face_info['centroid']
    return cv2.circle(image.copy(), (cx,cy), radius, color, thickness)


# Calculate Runtime

#stop = timeit.default_timer()
#total_time = stop - start

# output running time in a nice format.
#mins, secs = divmod(total_time, 60)
#hours, mins = divmod(mins, 60)

#sys.stdout.write("Total running time: %d:%d:%d.\n" % (hours, mins, secs))


# Servo Movement to control camera pointing direction based on centroid

# TODO


def main():
    objects = object_detection(IMAGE)
    depth   = depth_extrator(IMAGE)

    human = get_closest_human(objects,depth)

    # draw a box around the closest human
    if human:
        output = draw_face_box(IMAGE, human)
        #output = draw_face_centroid(output, human)
        cv2.imshow("PEEKABOO", output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
