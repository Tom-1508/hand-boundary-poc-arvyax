# **Hand Tracking Boundary Interaction – POC**

A simple real-time prototype demonstrating **hand/fingertip tracking** and **virtual boundary interaction detection** using only classical Computer Vision techniques.

This project was built as part of the Arvyax internship assignment.

---

## **🎯 Objective**

Track the user’s hand using a webcam and detect when it approaches or touches a **virtual object** on the screen.
The system classifies the interaction into:

* **SAFE** – Hand is far from the boundary
* **WARNING** – Hand is approaching
* **DANGER** – Hand is very close or touching
* Displays **“DANGER DANGER”** on screen during danger state

---

## **🚀 Features**

* Real-time hand/fingertip tracking (10–30 FPS on CPU)
* No MediaPipe, OpenPose, or pose APIs
* Based only on classical CV:

  * HSV color segmentation
  * Morphological filtering
  * Contours + convex hull
  * Farthest-point fingertip estimation
* Distance-based state classification
* Clear on-screen visual feedback
* Adjustable skin-color detection using HSV trackbars

---

## **🛠 Tech Stack**

* Python
* OpenCV
* NumPy

---

## **📦 Installation**

```bash
pip install opencv-python numpy
```

---

## **▶️ Running the Prototype**

```bash
python hand_boundary_poc.py
```

The webcam window will open.

If your hand isn’t detected properly, adjust the **HSV trackbars** to match your skin color.

---

## **🧠 How it Works (Short Overview)**

1. Webcam video is read frame-by-frame
2. Hand is detected using **skin-color segmentation** in HSV
3. Largest contour = hand region
4. Fingertip = point farthest from the contour’s center
5. A virtual rectangle is drawn in the center
6. Fingertip distance to the rectangle defines the state:

   * Far → SAFE
   * Near → WARNING
   * Touching/Inside → DANGER
7. Screen overlays show the current state and warning message

---

## **🎥 Demo**

Move your hand toward the virtual box:
SAFE → WARNING → **DANGER (flashing “DANGER DANGER”)**

video youtube link : [https://youtu.be/TT7bG3wuJPs]

---

## **📁 File Structure**

```
hand_boundary_poc.py      # main prototype script
README.md                 # this file
```

---

## **🙌 Notes**

* Lighting affects skin detection – use the HSV sliders to calibrate.
* Works best with uncluttered backgrounds.
* Easily extendable with better fingertip detection or a small ML model if needed.

---
