# Autoencoder vs U-Net — Image Denoising

Comparing two deep learning architectures — a **Residual Autoencoder** and a **Residual U-Net** — for removing multiple types of noise from images, evaluated with **PSNR** and **SSIM**, and served through an interactive **Streamlit** app.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Overview

This project trains and compares two convolutional architectures on the task of image denoising:

- **Autoencoder**: a strided-convolution encoder → bottleneck → transposed-convolution decoder, with residual blocks at each stage.
- **U-Net**: the same residual-block design, but with skip connections between encoder and decoder stages to preserve fine spatial detail.

Both models are trained on paired (noisy, clean) images covering several distinct noise types, and evaluated overall and per-noise-type using PSNR and SSIM.

## 🗂️ Dataset

- **Source**: [Multi Noises for Image Denoising](https://www.kaggle.com/datasets/goutham1208/multi-noises-for-image-denoising) (Kaggle)
- Images are resized to `256×256` and normalized to `[0, 1]`.
- Data is split into train / validation / test sets (80% / 10% / 10%).

## 🧠 Models

| Component        | Autoencoder                         | U-Net                                  |
|-------------------|--------------------------------------|-----------------------------------------|
| Encoder           | Strided Conv2D + residual blocks     | Conv2D + residual blocks + strided down |
| Bottleneck        | Residual block, 256 filters          | Residual block, 256 filters             |
| Decoder           | Conv2DTranspose + residual blocks    | Conv2DTranspose + skip connections      |
| Regularization    | BatchNorm, L2, Dropout               | BatchNorm, L2, Dropout                  |
| Loss              | MAE                                  | MAE                                     |
| Metrics           | PSNR, SSIM                           | PSNR, SSIM                              |

Training uses `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` callbacks.

## 📊 Results

The notebook produces:
- Training/validation loss, PSNR, and SSIM curves for both models.
- An overall test-set comparison table.
- A per-noise-type breakdown (how each model performs on each noise category).
- Visual side-by-side samples: noisy → Autoencoder output → U-Net output → clean.

## 🚀 Streamlit App

An interactive app (`app.py`) lets you:
- Upload a noisy image (and optionally its clean counterpart).
- Run it through the Autoencoder and/or U-Net models.
- View denoised outputs side by side, with PSNR/SSIM computed automatically if a clean reference is provided.

### Run locally

```bash
git clone https://github.com/<your-username>/autoencoder-vs-unet-denoising.git
cd autoencoder-vs-unet-denoising
pip install -r requirements.txt
```

Place your trained model weights inside a `models/` folder:

```
models/
├── best_AutoEncoder.keras
└── best_UNet.keras
```

Then launch the app:

```bash
streamlit run app.py
```

## 📁 Project Structure

```
.
├── autoencoder-vs-unet-denoising-image-task.ipynb   # Training & evaluation notebook
├── app.py                                            # Streamlit inference app
├── requirements.txt                                  # Python dependencies
├── models/                                           # Trained .keras model files (not included)
└── README.md
```

## 🛠️ Tech Stack

- TensorFlow / Keras
- NumPy, Pandas, Matplotlib
- scikit-learn (train/val/test split)
- Streamlit (deployment)

## 📄 License

This project is released under the MIT License.

---

## 🇸🇦 نبذة بالعربي

هذا المشروع بيقارن بين معماريتين للتعلم العميق — **Autoencoder** و **U-Net** (بمكونات Residual) — في مهمة إزالة الضوضاء (Denoising) من الصور، باستخدام مقاييس **PSNR** و **SSIM**، مع تطبيق **Streamlit** تفاعلي لتجربة الموديلات مباشرة عن طريق رفع صورة والمقارنة بين نتائج الموديلين.
