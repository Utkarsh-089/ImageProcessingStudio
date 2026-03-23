Image Processing Studio (Tkinter + OpenCV)

A powerful desktop-based Image Processing GUI application built with Python, Tkinter, and OpenCV. This tool allows users to load images, apply real-time enhancements, perform batch processing, and export results with ease.

✨ Features
🧰 Core Functionality
Load and preview images
Apply real-time image processing
Side-by-side comparison (Original vs Processed)
Zoom controls for better inspection
Reset image or full settings
🎛️ Image Processing Options
Grayscale conversion
Auto deskew (document correction)
Smoothing filters:
Gaussian Blur
Median Blur
Bilateral Filter
Edge detection (Canny)
Contrast & Brightness adjustment
CLAHE (Adaptive Histogram Equalization)
📊 Visualization
RGB Color Histogram (live update)
PSNR (Peak Signal-to-Noise Ratio) calculation
⚡ Batch Processing
Process entire folders of images
Automatic saving of:
Processed images
Side-by-side comparisons
Optional PDF reports
📄 Export Options
Save processed image (JPG/PNG)
Export side-by-side comparison
Generate PDF reports (requires reportlab)
🖥️ UI Highlights
Scrollable modern GUI
Real-time updates with debouncing
Clean layout with preview panels
Interactive controls and sliders
📦 Requirements

Install dependencies using pip:

pip install opencv-python pillow numpy reportlab
🔧 Built-in Libraries Used
tkinter (GUI)
threading
os
🚀 How to Run
python main.py

Replace main.py with your script filename if different.

📂 Project Structure
.
├── main.py          # Main application script
├── README.md        # Project documentation
└── sample_image.png # Optional sample image
🎯 Presets

Quick presets for common tasks:

Preset	Description
Document Enhance	Deskew + grayscale + CLAHE
Photo Enhance	Smooth + contrast boost
Edges	Edge detection mode
🧠 Key Concepts Used
OpenCV image transformations
Histogram visualization
Adaptive thresholding & CLAHE
Image compression (JPEG quality control)
Multithreading for smooth UI
📌 Optional Feature
PDF Report Export

Includes:

Side-by-side image
PSNR value
Processing parameters

Enable by installing:

pip install reportlab
⚠️ Notes
Large images may take longer to process
Batch processing runs in background threads
PDF export is disabled if reportlab is not installed

👨‍💻 Author

Developed with love by Utkarsh Chauhan using Python, OpenCV, and Tkinter.