import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# Load ResNet
resnet = models.resnet18(pretrained=True)
resnet.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def get_features(image):
    img = Image.fromarray(image)
    img = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        features = resnet(img)
    
    return features



from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)




known_img = cv2.imread("image.png")
known_features = get_features(known_img)



import torch.nn.functional as F

while True:
    ret, frame = cap.read()

    results = model(frame)

    for box in results[0].boxes:
        cls = int(box.cls[0])

        if cls == 0:  # person
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            person = frame[y1:y2, x1:x2]

            try:
                person_features = get_features(person)

                similarity = F.cosine_similarity(
                    known_features, person_features
                )

                if similarity > 0.7:
                    label = "Known Person"
                else:
                    label = "Unknown"

            except:
                label = "Error"

            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame, label, (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,(0,255,0),2)

    cv2.imshow("Smart Camera", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()