import torch
import cv2
from openai import OpenAI
from config import openai_api_key

from models.experimental import attempt_load
from utils.datasets import LoadImages
from utils.general import non_max_suppression, scale_coords, check_img_size
from utils.torch_utils import select_device

# GPT client
client = OpenAI(api_key=openai_api_key)

# Load model
weights = 'weights/baseline/best.pt'
imgsz = 640
device = select_device('')
model = attempt_load(weights, map_location=device)
stride = int(model.stride.max())
imgsz = check_img_size(imgsz, s=stride)
model.eval()
names = model.module.names if hasattr(model, 'module') else model.names

# Input source (image, video, webcam)
source = 'KITTI/images/val/000015.png'
dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=True)

frame_count = 0  # used to control GPT frequency

for path, img, im0s, vid_cap in dataset:
    frame_count += 1

    img = torch.from_numpy(img).to(device).float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)
    with torch.no_grad():
        pred = model(img)[0]
        pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)[0]
    if pred is not None and len(pred):
        pred[:, :4] = scale_coords(img.shape[2:], pred[:, :4], im0s.shape).round()

    # Build detection info
    detected = []
    if pred is not None and len(pred):
        for *xyxy, conf, cls in pred:
            label = names[int(cls)]
            detected.append(f"a {label}")

    #GPT prompt
    if detected and (not hasattr(dataset, 'mode') or dataset.mode == 'image' or frame_count % 30 == 0):
        # Only call GPT every 30 frames (for video); always call for image
        prompt = (
                "You are an intelligent in-vehicle driving assistant. You receive object detection results from a front-facing camera image. "
                "In this image, the left side corresponds to the vehicle's left, and the right side to its right. "
                "Based on this, infer where each object is located relative to the vehicle, using clear spatial terms such as 'front-left', 'front-right', 'center', or 'right side'. "
                "Avoid any technical terms like bounding boxes, coordinates, or confidence levels. "
                "Generate a short, natural-sounding driving reminder that a real vehicle assistant would speak aloud. "
                "Make sure to include spatial awareness in your phrasing, and prioritize concise and safety-relevant information.\n\n"
                "Here are the detected objects:\n" +
                "\n".join(detected) +
                "\n\nNow provide a concise verbal driving reminder based on this scene."
        )

        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}]
            )
            print("\n==== Driving Reminder ====")
            print(response.choices[0].message.content)
        except Exception as e:
            print(f"[OpenAI API Error] {e}")
    elif not detected:
        print("No objects detected.")

    # Visualization
    if pred is not None and len(pred):
        for *xyxy, conf, cls in pred:
            label = f"{names[int(cls)]}"
            xyxy = [int(x.item()) for x in xyxy]
            cv2.rectangle(im0s, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
            cv2.putText(im0s, label, (xyxy[0], xyxy[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    # Show result
    cv2.imshow("Detection", im0s)

    # For image: block until key press, then exit
    if not hasattr(dataset, 'mode') or dataset.mode == 'image':
        cv2.waitKey(0)
        break
    # For video/webcam: wait 1ms, press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
