AR Virtual Screen Using Hand Gestures

Project Overview

AR Virtual Screen is a Python-based computer vision project that creates an interactive virtual display using real-time hand tracking. Users can control a floating screen using both hands through a webcam without touching the computer.

Features

* Real-time two-hand detection.
* Four-corner virtual screen positioning.
* Hand-based screen positioning.
* Perspective transformation.
* Smooth screen movement.
* Transparent holographic display.
* Neon glowing borders.
* Face mesh visualization.
* Three visual modes.
* Animated futuristic interface.

Technologies Used

* Python
* OpenCV
* MediaPipe
* NumPy

Installation

Install the required dependencies:

pip install -r requirements.txt

How to Run

Run the following command in the project terminal:

python ar_virtual_screen.py

Alternatively:

python main.py

Controls

* Press M to change visual modes.
* Press Q to exit the application.

How It Works

The application captures live video through a webcam and detects hand landmarks using MediaPipe. The thumb and index fingertips are used to calculate four screen corners. OpenCV applies perspective transformation to create a virtual display between the hands. Face Mesh provides additional facial visualization effects.

Project Structure

* ar_virtual_screen.py – Main AR application.
* main.py – Application entry point.
* requirements.txt – Required Python libraries.
* README.md – Project documentation.

Future Enhancements

* Advanced hand gesture controls.
* Improved holographic effects.
* Interactive content inside the virtual screen.
* Additional visual animations.
* Improved tracking accuracy.

Conclusion

This project demonstrates the use of computer vision and hand tracking to create an interactive, touch-free virtual screen experience.