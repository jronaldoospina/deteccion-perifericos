import numpy as np
import cv2 as cv
import random
import os

os.environ["CORE_MODEL_SAM_ENABLED"] = "False"
os.environ["CORE_MODEL_SAM2_ENABLED"] = "False"
os.environ["CORE_MODEL_GAZE_ENABLED"] = "False"
os.environ["YOLO_WORLD_ENABLED"] = "False"

from inference import get_model

MODEL_ID = "project-1-peripherals-inventory-qc-qfupc-9nepg/6"
API_KEY = "sFfSRCcASNNAw5vmuAww"  


# Inicializa el modelo YOLOv11 
model = get_model(model_id=MODEL_ID, api_key=API_KEY)


cap = cv.VideoCapture(0)

def getColours(cls_num):
    random.seed(cls_num)
    return tuple(random.randint(0, 255) for _ in range(3))

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Presiona 'q' para salir")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo leer el frame")
        break

    results = model.infer(frame)[0]

    for prediction in results.predictions:
        if prediction.confidence > 0.4:
            x1 = int(prediction.x - prediction.width / 2)
            y1 = int(prediction.y - prediction.height / 2)
            x2 = int(prediction.x + prediction.width / 2)
            y2 = int(prediction.y + prediction.height / 2)

            class_name = prediction.class_name
            conf = prediction.confidence
            colour = getColours(class_name)

            cv.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv.putText(frame, f"{class_name} {conf:.2f}",
                       (x1, max(y1 - 10, 20)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    cv.imshow('Peripherals Detection', frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()