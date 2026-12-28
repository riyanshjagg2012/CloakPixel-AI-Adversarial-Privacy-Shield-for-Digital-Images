import streamlit as st
from PIL import Image
import io
# Replace these two names with your actual model-loader and cloaking functions in app.py
from app import load_model, cloak_image

st.set_page_config(page_title="CloakPixel AI", layout="wide")
st.title("CloakPixel AI")
st.caption("Hosted demo: images are processed in memory on a remote server, not offline.")

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

uploaded = st.file_uploader("Upload portrait photo", type=["png", "jpg", "jpeg"])
webcam = st.camera_input("Or capture with webcam")
epsilon = st.slider("Perturbation budget (Epsilon)", 0.005, 0.050, 0.025, step=0.005)
source = webcam or uploaded

if source and st.button("Protect Portrait"):
    img = Image.open(source).convert("RGB")
    with st.spinner("Applying adversarial perturbation..."):
        cloaked_img, noise_map, metrics = cloak_image(model, img, epsilon=epsilon)

    col1, col2, col3 = st.columns(3)
    col1.image(img, caption="Original")
    col2.image(cloaked_img, caption="Cloaked")
    col3.image(noise_map, caption="Amplified Noise Map")

    buf = io.BytesIO()
    cloaked_img.save(buf, format="PNG")
    st.download_button("Download PNG", buf.getvalue(), file_name="cloaked.png", mime="image/png")
