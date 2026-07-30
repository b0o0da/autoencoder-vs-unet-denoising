import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Autoencoder vs U-Net Denoising", layout="wide")

IMG_SIZE = 256

AE_MODEL_PATH = "models/best_AutoEncoder.keras"
UNET_MODEL_PATH = "models/best_UNet.keras"


def psnr_metric(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)


def ssim_metric(y_true, y_pred):
    return tf.image.ssim(y_true, y_pred, max_val=1.0)


CUSTOM_OBJECTS = {"psnr_metric": psnr_metric, "ssim_metric": ssim_metric}


@st.cache_resource
def load_models():
    models = {}
    if os.path.exists(AE_MODEL_PATH):
        models["Autoencoder"] = tf.keras.models.load_model(
            AE_MODEL_PATH, custom_objects=CUSTOM_OBJECTS, compile=False
        )
    if os.path.exists(UNET_MODEL_PATH):
        models["U-Net"] = tf.keras.models.load_model(
            UNET_MODEL_PATH, custom_objects=CUSTOM_OBJECTS, compile=False
        )
    return models


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(image).astype(np.float32) / 255.0
    return arr


def postprocess_image(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def compute_metrics(clean: np.ndarray, pred: np.ndarray):
    clean_t = tf.convert_to_tensor(clean[np.newaxis, ...], dtype=tf.float32)
    pred_t = tf.convert_to_tensor(pred[np.newaxis, ...], dtype=tf.float32)
    psnr = float(tf.image.psnr(clean_t, pred_t, max_val=1.0).numpy()[0])
    ssim = float(tf.image.ssim(clean_t, pred_t, max_val=1.0).numpy()[0])
    return psnr, ssim


st.title("🖼️ Autoencoder vs U-Net — Image Denoising")
st.write(
    "Upload a noisy image (and optionally its clean version) to compare how a "
    "Residual Autoencoder and a Residual U-Net remove noise, side by side."
)

models = load_models()

if not models:
    st.warning(
        "No trained models found. Place `best_AutoEncoder.keras` and/or "
        "`best_UNet.keras` inside a `models/` folder next to `app.py`."
    )

with st.sidebar:
    st.header("Options")
    available = list(models.keys()) if models else ["Autoencoder", "U-Net"]
    selected_models = st.multiselect(
        "Models to run", options=available, default=available
    )
    st.markdown("---")
    st.caption(f"Images are resized to {IMG_SIZE}×{IMG_SIZE} before inference.")

col_up1, col_up2 = st.columns(2)
with col_up1:
    noisy_file = st.file_uploader(
        "Noisy image", type=["png", "jpg", "jpeg"], key="noisy"
    )
with col_up2:
    clean_file = st.file_uploader(
        "Clean image (optional, for metrics)", type=["png", "jpg", "jpeg"], key="clean"
    )

if noisy_file is not None:
    noisy_img = preprocess_image(Image.open(noisy_file))
    clean_img = preprocess_image(Image.open(clean_file)) if clean_file else None

    n_cols = 1 + len(selected_models) + (1 if clean_img is not None else 0)
    cols = st.columns(n_cols)

    cols[0].image(noisy_img, caption="Noisy Input", use_container_width=True)

    for i, model_name in enumerate(selected_models, start=1):
        model = models.get(model_name)
        if model is None:
            cols[i].info(f"{model_name} model not loaded.")
            continue
        pred = model.predict(noisy_img[np.newaxis, ...], verbose=0)[0]
        caption = model_name
        if clean_img is not None:
            psnr, ssim = compute_metrics(clean_img, pred)
            caption += f"\nPSNR: {psnr:.2f} dB | SSIM: {ssim:.3f}"
        cols[i].image(postprocess_image(pred), caption=caption, use_container_width=True)

    if clean_img is not None:
        cols[-1].image(clean_img, caption="Clean (Ground Truth)", use_container_width=True)
else:
    st.info("Upload a noisy image to get started.")

st.markdown("---")
st.caption(
    "Project: Comparing a Residual Autoencoder and a Residual U-Net trained on the "
    "'Multi Noises for Image Denoising' dataset, evaluated with PSNR and SSIM."
)
