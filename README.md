Webcam-Gesture-Based-3D-Desktop-Controller — Implementation Plan

Contributor: @AmardeepBaitha

##Overview:

This project builds a real-time computer vision system using Python, OpenCV, and Google MediaPipe to detect 21 hand landmarks from a standard laptop webcam and translate natural hand gestures into interactive 3D object or desktop controls.

##Proposed Architecture & Tech Stack:

Language: Python 3
Video Capture & Rendering: OpenCV (cv2)
Hand Landmark Detection: Google MediaPipe HandLandmarker (VIDEO mode)
Gesture Classification: Geometric distance and finger-extension rules over normalized 21-point hand coordinates
Target Integration: Three.js via Python WebSockets (or PyAutoGUI for desktop control)


##4-Week Implementation Roadmap

Week 1 — Webcam & Hand Tracking Setup: Capture live webcam frames, detect all 21 hand landmarks at ~30 FPS on CPU, render a real-time skeleton overlay, and monitor FPS.

Week 2 — Gesture Recognition (Core MVP): Implement rule-based detection for Pinch, Open Palm, Peace Sign, and Pointing gestures with frame-history smoothing and debouncing.

Week 3 — 3D / Desktop Control Integration: Connect recognized gestures to a virtual 3D scene (grab, move, rotate, scale) or desktop actions.

Week 4 — Polish & Demo: Refine tracking stability across lighting conditions, add a clean status HUD, document learnings, and record a 2-minute demo video.