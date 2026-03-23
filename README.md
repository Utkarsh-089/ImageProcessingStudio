Here’s your cleaned and properly formatted **README.md** file ready for GitHub:

````markdown
# 🖼️ Image Processing Studio

A desktop application for real-time image processing built with **Python, Tkinter, and OpenCV**. Load images, apply enhancements, compare results side-by-side, and export in multiple formats.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Enabled-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Features

### 🔧 Processing Tools
- Grayscale conversion and auto-deskew for documents  
- Smoothing filters:
  - Gaussian
  - Median
  - Bilateral  
- Canny edge detection  
- Contrast, brightness, and CLAHE adjustments  

### 📊 Visualization & Analysis
- Side-by-side original vs. processed comparison  
- Live RGB histogram  
- PSNR (Peak Signal-to-Noise Ratio) metrics  
- Zoom controls for detailed inspection  

### ⚡ Batch & Export
- Process entire folders with background threading  
- Save as JPG/PNG with quality control  
- Export comparison images  
- Generate PDF reports *(requires reportlab)*  

---

## 🚀 Quick Start

### 📦 Installation

```bash
pip install opencv-python pillow numpy
pip install reportlab  # optional, for PDF export
````

### ▶️ Run

```bash
python main.py
```

---

## 🎯 Presets

| Preset           | What it does               |
| ---------------- | -------------------------- |
| Document Enhance | Deskew → Grayscale → CLAHE |
| Photo Enhance    | Smoothing → Contrast boost |
| Edges            | Canny edge detection       |

---

## 📁 Project Structure

```
.
├── main.py           # Application entry point
├── README.md
└── sample_image.png  # Optional test image
```

---

## ⚠️ Notes

* Large images may process slowly; UI remains responsive using threading
* PDF export requires `reportlab` — feature disables automatically if not installed

---

## ❤️ Author

Built with love by **Utkarsh Chauhan**

```

---

If you want to level this up further, I can:
- Add a **GIF demo section** (huge impact 🔥)
- Include **download/release buttons**
- Make it **resume/portfolio optimized** 🚀
```
