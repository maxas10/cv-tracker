#@markdown We implemented some functions to visualize the hand landmark detection results. <br/> Run the following cell to activate the functions.
from mediapipe.framework.formats import landmark_pb2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

all_circles = []

def draw_landmarks_on_image(rgb_image, detection_result):
  global y
  global all_circles

  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  annotated_image = np.copy(rgb_image)

  mp_drawing = mp.solutions.drawing_utils
  mp_hands = mp.solutions.hands

  # Loop through the detected hands to visualize.
  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]

    # Draw the hand landmarks.
    hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    hand_landmarks_proto.landmark.extend([
      landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in hand_landmarks
    ])
    # solutions.drawing_utils.draw_landmarks(
    #   annotated_image,
    #   hand_landmarks_proto,
    #   None, # solutions.hands.HAND_CONNECTIONS,
    #   landmark_drawing_spec=red_landmarks_style,
    #   connection_drawing_spec=None)

    # for landmark in hand_landmarks:
    h, w, _ = annotated_image.shape
    cx8, cy8 = int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h)
    cx5, cy5 = int(hand_landmarks[5].x * w), int(hand_landmarks[5].y * h)
    retract = 45
    #     cv2.circle(annotated_image, (cx, cy), 10, (0, 0, 255), thickness=-1)
    # if abs(cy5-cy8) > abs(cx5-cx8):
    #     if cy5-cy8 > retract:
    #         all_circles.append([annotated_image, (cx8, cy8), 10, (0,0,0), -1])
    #         cv2.line(annotated_image, (cx8, cy8), (cx5, cy5), (0,0,0), 2)
    #     if cy8-cy5 > retract:
    #         all_circles.append([annotated_image, (cx8, cy8), 10, (0,0,0), -1])
    #         cv2.line(annotated_image, (cx8, cy8), (cx5, cy5), (0,0,0), 2)
    # else:
    #     if cx5-cx8 > retract:
    #         all_circles.append([annotated_image, (cx8, cy8), 10, (0,0,0), -1])
    #         cv2.line(annotated_image, (cx8, cy8), (cx5, cy5), (0,0,0), 2)
    #     if cx8-cx5 > retract:
    #         all_circles.append([annotated_image, (cx8, cy8), 10, (0,0,0), -1])
    #         cv2.line(annotated_image, (cx8, cy8), (cx5, cy5), (0,0,0), 2)
    all_circles.append([annotated_image, (cx8, cy8), 10, (0,0,0), -1])
    cv2.line(annotated_image, (cx8, cy8), (cx5, cy5), (0,0,0), 5)
    cv2.circle(annotated_image, (cx5, cy5), 10, (0, 0, 255), thickness=-1)

    #8,5,4
    # cv2.circle(annotated_image, (int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h)), 10, (0, 0, 255), thickness=-1)

    for circle in all_circles:
        cv2.circle(circle[0], circle[1], circle[2], circle[3], thickness=circle[4])

    height,width,_ = annotated_image.shape
    text_x = int(cx8)
    text_y = int(cy8) - MARGIN

    cv2.putText(annotated_image, f"({round(cx8, 3)}, {round(cy8, 3)})",
                (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)
    # Get the top left corner of the detected hand's bounding box.
    # height, width, _ = annotated_image.shape
    # x_coordinates = [landmark.x for landmark in hand_landmarks]
    # y_coordinates = [landmark.y for landmark in hand_landmarks]
    # text_x = int(min(x_coordinates) * width)
    # text_y = int(min(y_coordinates) * height) - MARGIN

    # # Draw handedness (left or right hand) on the image.
    # cv2.putText(annotated_image, f"{handedness[0].category_name}",
    #             (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
    #             FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)
  return annotated_image

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options,num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

# STEP 3: Load the input image.

def resize(img, scale=1):
    width = int(img.shape[1] * scale)
    height = int(img.shape[0] * scale)
    dimensions = (width, height)
    return cv2.resize(img, dimensions, interpolation=cv2.INTER_AREA)

video = cv2.VideoCapture(0)
while True:
   ret, frame = video.read()
   frame = resize(frame)
#    frame = cv2.imread("./victory.jpg")

#    cv2.imshow("Video", frame)

   rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
   mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
   detection_result = detector.detect(mp_image)
   annotated_frame = draw_landmarks_on_image(frame, detection_result)

   h,w,z = frame.shape
   blank = np.zeros((h,w, z), np.uint8)
   blank.fill(255)

   
   for circle in all_circles:
       cv2.circle(blank, circle[1], circle[2], circle[3], thickness=circle[4])
   cv2.imshow("Canvas", blank)

   cv2.imshow('video', annotated_frame)
   if cv2.waitKey(20) & 0xFF == ord('d'):
     break

# STEP 4: Detect hand landmarks from the input image.

video.release()
cv2.destroyAllWindows()