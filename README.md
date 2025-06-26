# RGB-Thermal Image Overlay Algorithm

This project provides an advanced algorithm to **align and overlay thermal images onto RGB images** using deep learning-based feature matching (SuperGlue) for robust, high-accuracy results.  
It supports **automatic batch processing** of image pairs and includes a manual fallback for difficult cases.

---

## 📂 Folder Structure

```
RGB-Thermal-Image-Overlay-Algorithm/
│
├── input-images/                # Place your input images here
│   ├── <ID>_T.JPG               # Thermal image (e.g., DJI_20250530121540_0001_T.JPG)
│   └── <ID>_Z.JPG               # RGB image (e.g., DJI_20250530121540_0001_Z.JPG)
│
├── output_aligned_images/       # Aligned thermal & RGB images will be saved here
│
├── SuperGluePretrainedNetwork/  # SuperGlue repo (see setup below)
│
├── RGB-Thermal Overlay Algorithm.py           # Main script (automatic alignment)
├── RGB-Thermal Overlay Algorithm.py_Manual.py # Manual point selection script
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Features

- **Automatic alignment** of thermal and RGB images using SuperGlue (deep learning feature matcher).
- **Batch processing**: Automatically finds and processes all valid image pairs in `input-images/`.
- **Manual fallback**: Use manual point selection if automatic alignment fails.
- **Robust to resolution and perspective differences**.
- **Easy integration**: Just drop your images in the folder and run the script.

---

## 🛠️ Setup Instructions

### 1. Clone this repository and SuperGlue

> **Important:** Before running the project, you must clone the SuperGluePretrainedNetwork repository inside your project folder. This folder is ignored by git and will not be pushed to GitHub.

```bash
git clone https://github.com/yourusername/RGB-Thermal-Image-Overlay-Algorithm.git
cd RGB-Thermal-Image-Overlay-Algorithm
git clone https://github.com/magicleap/SuperGluePretrainedNetwork.git
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:**  
> If you are running on a server or headless environment, you may want to use `opencv-python-headless` instead of `opencv-python`.

---

## 📸 How to Use

### 1. Prepare your images

- Place all your image pairs in the `input-images/` folder.
- Each pair must follow this naming convention:
  - `XXXX_T.JPG` – Thermal image
  - `XXXX_Z.JPG` – RGB image
  - `XXXX` is the shared identifier for the pair (e.g., `DJI_20250530121540_0001`).

### 2. Run the automatic alignment script

```bash
python "RGB-Thermal Overlay Algorithm.py"
```

- The script will process all valid pairs and save:
  - The aligned thermal image as `XXXX_T-A.JPG`
  - The original RGB image as `XXXX_Z.JPG`
- Both outputs are saved in `output_aligned_images/`.

### 3. (Optional) Manual alignment

If automatic alignment fails for a pair, use the manual script:

```bash
python "RGB-Thermal Overlay Algorithm.py_Manual.py"
```
- Follow the on-screen instructions to select corresponding points.

---

## 🗂️ Output Example

After running the script, your `output_aligned_images/` folder will look like:

```
output_aligned_images/
├── DJI_20250530121540_0001_T-A.JPG   # Aligned thermal image
├── DJI_20250530121540_0001_Z.JPG     # Original RGB image
├── ...
```

---

## ❓ Troubleshooting

- **Image not found:**  
  Ensure your images are in `input-images/` and named exactly as specified.
- **Not enough matches:**  
  Some image pairs may not have enough common features for automatic alignment. Use the manual script in such cases.
- **SuperGlue errors:**  
  Make sure the `SuperGluePretrainedNetwork` folder is present and all dependencies are installed.

---

## 📝 Credits

- [SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork) by Magic Leap
- OpenCV, PyTorch, Kornia, Matplotlib

---

## 📄 License

This project is for educational and research purposes.  
For commercial use, please check the licenses of all dependencies.

---

## 🤝 Contributing

Pull requests and suggestions are welcome!

---

**Made with ❤️ for robust RGB-Thermal image fusion.**
