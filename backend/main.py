import os
import cv2
import uuid
import random
import io
import base64
import shutil

import numpy as np
import torch
import timm
from torchvision import transforms
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from model import get_model

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# IMAGE MODEL 
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_MODEL_PATH = os.path.join(BASE_DIR, "imageModel.pth")
IMAGE_MOCK = not os.path.exists(IMAGE_MODEL_PATH)

image_model = None
cam = None

if not IMAGE_MOCK:
    image_model = get_model()
    image_model.load_state_dict(torch.load(IMAGE_MODEL_PATH, map_location="cpu"))
    image_model.eval()
    print("✅ Image model loaded")

    target_layers = [image_model.layer4[-1]]
    cam = GradCAM(model=image_model, target_layers=target_layers)
    print("✅ GradCAM ready")
else:
    print("⚠️ Image mock mode — place image model in backend folder")

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ==============================================================================
# VIDEO MODEL — MViTv2
# ==============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VIDEO_MODEL_PATH = os.path.join(BASE_DIR, "best_vit_model.pth")
VIDEO_MOCK = not os.path.exists(VIDEO_MODEL_PATH)

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

video_model = None

if not VIDEO_MOCK:
    try:
        video_model = timm.create_model(
            'mvitv2_base_cls', pretrained=False, num_classes=2
        )
        video_model.load_state_dict(
            torch.load(VIDEO_MODEL_PATH, map_location=DEVICE)
        )
        video_model.to(DEVICE)
        video_model.eval()
        print("✅ Video model loaded")
    except Exception as e:
        print(f"❌ Video model failed: {e} — mock mode")
        video_model = None
        VIDEO_MOCK = True
else:
    print("⚠️ Video mock mode — place best_vit_model.pth in backend folder")

video_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def extract_frames(video_path: str, max_frames: int = 16):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 1
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    step = max(1, total_frames // max_frames) if total_frames > 0 else fps

    frames = []
    idx = 0

    while len(frames) < max_frames:
        ok, img = cap.read()
        if not ok:
            break

        if idx % step == 0:
            frame = Image.fromarray(
                cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            )
            frames.append(video_transform(frame))

        idx += 1

    cap.release()
    return frames


# ==============================================================================
# ROUTES
# ==============================================================================
@app.get("/")
def home():
    return {
        "message": "Deepfake Detection API is running",
        "image_mock_mode": IMAGE_MOCK,
        "video_mock_mode": VIDEO_MOCK,
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image_pil = Image.open(io.BytesIO(contents)).convert("RGB")

        if IMAGE_MOCK:
            return {
                "prediction": "Real",
                "confidence": 72.0,
                "explanation_image": None,
                "mock_mode": True,
            }

        image_tensor = image_transform(image_pil).unsqueeze(0)

        with torch.no_grad():
            outputs = image_model(image_tensor)
            confidence = torch.sigmoid(outputs).item()

        predicted = 1 if confidence >= 0.5 else 0
        label = "Real" if predicted == 1 else "Fake"

        targets = [ClassifierOutputTarget(0)]
        grayscale_cam = cam(input_tensor=image_tensor, targets=targets)

        heatmap = grayscale_cam[0]
        rgb_image = np.array(image_pil.resize((224, 224))) / 255.0
        visualization = show_cam_on_image(rgb_image, heatmap, use_rgb=True)

        _, buffer = cv2.imencode(".png", visualization)
        heatmap_base64 = base64.b64encode(buffer).decode("utf-8")

        return {
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "explanation_image": heatmap_base64,
            "mock_mode": False,
        }

    except Exception as e:
        return {"error": str(e)}


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    allowed = {".mp4", ".avi", ".mov", ".mkv"}
    ext = os.path.splitext(file.filename)[-1].lower()

    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported type '{ext}'. Allowed: {allowed}"
        )

    tmp_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}{ext}")

    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        frames = extract_frames(tmp_path, max_frames=16)

        if not frames:
            raise HTTPException(
                status_code=422,
                detail="No frames extracted"
            )

        if VIDEO_MOCK:
            rng = random.Random(len(frames) * 42)
            scores = [rng.uniform(0.3, 0.99) for _ in frames]
            avg = sum(scores) / len(scores)

            label = "Manipulated" if avg > 0.55 else "Real"
            conf = round(avg * 100 if label == "Manipulated" else (1 - avg) * 100, 2)

            return JSONResponse({
                "filename": file.filename,
                "verdict": label,
                "confidence": conf,
                "frames_analyzed": len(frames),
                "per_frame_scores": [round(s * 100, 2) for s in scores],
                "mock_mode": True,
            })

        batch = torch.stack(frames).to(DEVICE)

        with torch.no_grad():
            logits = video_model(batch)
            probs = torch.softmax(logits, dim=1)

        manip_scores = probs[:, 0].cpu().tolist()
        avg = sum(manip_scores) / len(manip_scores)

        label = "Manipulated" if avg > 0.5 else "Real"
        confidence = round(
            avg * 100 if label == "Manipulated" else (1 - avg) * 100, 2
        )

        return JSONResponse({
            "filename": file.filename,
            "verdict": label,
            "confidence": confidence,
            "frames_analyzed": len(frames),
            "per_frame_scores": [round(s * 100, 2) for s in manip_scores],
            "mock_mode": False,
        })

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)