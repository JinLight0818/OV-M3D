# Goal

Finish OV-M3D desktop hardening and verification for Ubuntu 26.04 and Windows using the milestones in `.agent/PLANS.md`.

# Context

- Begin with the local files and the plan's Progress and Surprises & Discoveries. The known desktop baseline ends at `0ff59a2`.
- The reported launcher crash occurred in an environment containing OpenCV with Qt 5 and PySide6 with Qt 6. An original crash stack is still needed to confirm the cause.
- Fixed-vocabulary inference uses OpenVINO and headless OpenCV. Runtime input includes USB cameras, files and phone streams. Distance calibration is tied to source identity and resolution.

# Constraints

- Follow `AGENTS.md`. Keep existing user changes and demo media intact. Record Git publication and hardware checks using observed results.
- Use a separate Python 3.12 environment for export. Keep Torch and Ultralytics out of the default desktop venv and frozen bundle.
- Keep the current package layout and depth model. Leave INT8 and ESP32 integration in the desktop UI for later work.
- Continue independent checks when a dependency or device is unavailable. Record evidence and the steps still needed in the plan.

# Done-when

- Offscreen pytest and Ruff pass. The regular and frozen self-tests exercise a detector, and a Linux Xvfb run confirms the xcb plugin works.
- A clean desktop install contains only headless OpenCV and no Torch or Ultralytics. Adding a second OpenCV wheel makes the launcher exit before loading Qt or cv2.
- A live stream reconnects and returns newer frames. Detector and depth data for one captured frame produce the displayed measurements. A saved depth scale survives reopening the same profile.
- The plan records each validation result. `MANUAL_CHECKS.md` covers Wayland, iGPU, phone stream, physical depth accuracy and the legacy ToF path.
