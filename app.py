                        import streamlit as st
from PIL import Image

st.set_page_config(page_title="Skin Guard", page_icon="🩺")

st.title("Skin Guard")
st.subheader("AI-Based Skin Lesion Risk Awareness")

st.info(
    "This is an educational prototype, not a medical diagnostic tool."
)

uploaded_file = st.file_uploader(
    "Upload a skin lesion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    st.warning(
        "The AI prediction model is not connected yet. "
        "Please consult a qualified healthcare professional "
        "for any skin concerns."
    )
