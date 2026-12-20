# SentryVision

**Real-time handgun detection for security cameras.**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![YOLOv8](https://img.shields.io/badge/YOLOv8s-Ultralytics-purple) ![Streamlit](https://img.shields.io/badge/App-Streamlit-red) ![License](https://img.shields.io/badge/License-MIT-green)

SentryVision watches a webcam (or a video file), finds handguns using deep learning, and alerts you right away.

Graduation Project II · American University of Madaba · Fall 2026/2027

---

## What it does

- Shows the live webcam video in your browser
- Draws a box around any handgun it finds, with a confidence score
- Raises an alert when a gun is seen in **3 frames in a row**
- On each alert it:
  - 🔴 shows a red warning and a red border
  - 🔊 plays a sound
  - 🔔 shows a Windows notification
  - 📸 saves a photo
  - 🎬 saves a **15-second video clip** (5 seconds before + 10 seconds after the gun appeared)
- Waits **30 seconds** before it can alert again (so one event doesn't create many alerts)

---

## Results

The model was tested on **297 images it had never seen**:

| Score | Result | Meaning |
|---|---|---|
| Precision | **0.910** | 91% of alarms are real guns |
| Recall | **0.776** | It finds 78% of all guns |
| mAP50 | **0.872** | Main score (our goal was 0.70) |
| Speed | **~10 ms** per image | Fast enough for live video |

**Training curves** (losses go down, scores go up):

![Training results](runs/train/results.png)

**Model predictions on test images:**

![Predictions](runs/test/val_batch0_pred.jpg)

---

## How it works

1. **Model:** YOLOv8s (a fast object detection model)
2. **Training:** started from a model that already knew 80 everyday objects, then taught it one new object: the pistol (*transfer learning*)
3. **Dataset:** 2,971 labeled pistol images from Roboflow
4. **App:** Streamlit (web page) + OpenCV (webcam)

---

## Folder structure

```
SentryVision/
├── pistol/        dataset (train / valid / test) + data.yaml
├── notebook/      01_dataset, 02_training, 03_evaluation
├── models/        best.pt  ← the trained model
├── runs/          training and test charts (made by YOLO)
├── app/           app.py   ← the web app
└── alerts/        saved photos and clips (made by the app)
```

---

## Setup (Windows)

**1. Install Python 3.11** from [python.org](https://www.python.org/downloads/)
(tick **"Add python.exe to PATH"** during install)

**2. Open the project folder** in VS Code, then open a terminal.

**3. Create a virtual environment and install the packages:**

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**4. Put the project at `C:\SentryVision`** (the paths in the notebooks and `app.py` point there), or change the `PROJECT` line at the top of each file.

**5. Download the dataset** (only needed for training) from [Roboflow](https://universe.roboflow.com/new-spx1n/pistol-roxld) in **YOLOv8** format and unzip it into `pistol/`.

> No NVIDIA graphics card? Use `pip install torch torchvision` instead. The app still works, just slower.

---

## Run the app

```bash
streamlit run app\app.py
```

Then in the browser:

1. Choose **Webcam** (or **Video file**)
2. Keep the confidence at **0.5**
3. Turn on **Start detection**

Alerts are saved in the `alerts/` folder as `snap_....jpg` and `clip_....mp4`.
Open the clips with the Windows video player.

To stop the app: press **Ctrl + C** in the terminal.

---

## Settings (top of `app.py`)

| Setting | Default | What it does |
|---|---|---|
| `MIN_FRAMES` | 3 | Gun must be seen in this many frames in a row |
| `COOLDOWN` | 30 | Seconds to wait before the next alert |
| `BEFORE` | 5 | Seconds of video saved before the alert |
| `AFTER` | 10 | Seconds of video saved after the alert |

The **confidence slider** (in the app) controls how sure the model must be:
- lower → catches more guns, but more false alarms
- higher → fewer false alarms, but may miss guns

---

## Train it yourself (optional)

Open the notebooks in order:

1. `01_dataset.ipynb`: check the dataset
2. `02_training.ipynb`: train the model (~40 min on an RTX 3050 Ti)
3. `03_evaluation.ipynb`: test the model and see the charts

> You don't need to retrain. The trained model is already in `models/best.pt`.

---

## Common problems

| Problem | Fix |
|---|---|
| "Could not open / read the camera" | Close other apps or browser tabs using the webcam, then restart |
| Training uses CPU, not GPU | Install the GPU version of PyTorch (see Setup) |
| "CUDA out of memory" | Lower the batch size in the training notebook (e.g. `batch=4`) |
| No Windows notification | Turn on notifications and turn off Do Not Disturb |

---

## Limitations

- The dataset has **no images without guns**, so the model sometimes gives false alarms on people or dark frames
- Struggles with **dark scenes** and **very small / far guns**
- Detects **handguns only** (no rifles or knives)
- A **student prototype**, not a real security product. Every alert should be checked by a person.

---

## Future work

- Add background (no-gun) images and retrain to reduce false alarms
- Detect more weapon types (rifles, knives)
- Support several cameras at once

---

## Credits

- **Dataset:** [Roboflow Universe, "pistol" dataset](https://universe.roboflow.com/new-spx1n/pistol-roxld) (CC BY 4.0)
- **Model:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Tools:** PyTorch, OpenCV, Streamlit

## Team

- **Mohammad Khaldoon Rababa** (2220125)
- **Sanad Mohammad Al-Zyoud** (2210258)

**Supervisors:** Dr. Iman Abu Hashish, Dr. Najla Al-Qawasmeh

---

## License

Code: [MIT](LICENSE). Dataset: CC BY 4.0 (Roboflow).
