
import json
from pathlib import Path

import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Skin Guard", page_icon="🩺")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pth"
CLASS_PATH = BASE_DIR / "class_names.json"

IMAGE_SIZE = 224

st.title("Skin Guard")
st.subheader("AI-Based Skin Lesion Risk Awareness")

st.info(
    "Educational prototype only. This application is not "
    "a medical diagnostic tool."
)

@st.cache_resource
def load_model():
    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(
        model.last_channel, len(class_names)
    )

    state_dict = torch.load(
        MODEL_PATH, map_location="cpu", weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()

    return model, class_names

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

uploaded_file = st.file_uploader(
    "Upload a skin lesion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyse Image"):
        try:
            if not MODEL_PATH.exists() or not CLASS_PATH.exists():
                st.error("Model files are missing.")
            else:
                model, class_names = load_model()

                input_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(
                        probabilities, dim=1
                    )

                predicted_class = class_names[predicted.item()]

                st.success("Experimental model prediction")
                st.write("Predicted category:", predicted_class)
                st.write(
                    "Model confidence:",
                    f"{confidence.item() * 100:.2f}%"
                )

                st.warning(
                    "This result is experimental and must not be "
                    "used to diagnose or rule out any medical condition. "
                    "Please consult a qualified healthcare professional."
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
