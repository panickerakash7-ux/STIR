# STIR Project Files

This document explains every file in the GitHub-ready STIR project.

## Root Files

### `app.py`

Main Streamlit application.

What it contains:

- Page styling for dark and light modes.
- Local email/password authentication.
- Local SQLite database setup and migrations.
- User-separated workout, sport, mind, and habit records.
- Weekly workout program data.
- Sports training program data.
- Combined Training Focus logic that pairs workout day with sport specialization.
- Meditation, breathwork, and habit modules.
- MediaPipe Pose Landmarker loading.
- OpenCV webcam processing.
- Workout rep-counting logic.
- Sports coach logging.
- Mind-state camera behavior analysis.
- Website-style top navigation.
- R&Q mode with chat, microphone question input, deep internet research, optional n8n/Airia webhook agents, source links, and browser voice replies.
- Weekly local learning model for next-week suggestions.
- Dedication and progress charts.

Key sections inside `app.py`:

- Constants and exercise libraries: define the app name, database path, workout split, sports programs, mind activities, and breathwork protocols.
- Styling: creates the black/white premium UI and light mode theme.
- Authentication: creates accounts, hashes passwords, verifies passwords, and signs users in/out.
- Database layer: creates and reads/writes SQLite tables.
- Pose logic: calculates joint angles and chooses MediaPipe landmarks.
- Exercise processors: count reps for push-ups, curls, squats, hinge patterns, raises, static holds, and jumping jacks.
- Mind tracker: estimates visible behavior only, such as stillness, posture, fidgeting, looking away, drowsiness cues, and breathing rhythm proxy.
- UI render functions: build the sign-in screen, top navigation, analyzer modes, combined daily plan, program, log, and database views.
- R&Q functions: read the signed-in user's data, detect question signals such as low sleep or soreness, search internet sources, call optional n8n/Airia webhook agents, answer questions, speak guidance in the browser, and convert this week's data into next-week recommendations.

### `requirements.txt`

Python dependencies required to run the project.

Main packages:

- `streamlit`: web app framework.
- `opencv-python`: webcam, drawing, image/video processing.
- `mediapipe`: pose landmark detection.
- `numpy`: numerical calculations and frame generation.
- `pandas`: tables and dataframe displays.
- `requests`: downloads the pose model if needed.
- `SpeechRecognition`: transcribes recorded coach questions when microphone input is used.

### `README.md`

Main GitHub project documentation.

Includes:

- Overview.
- Features.
- Tech stack.
- Architecture pipeline.
- How to run.
- Local database details.
- Coach flow.
- Mind-state tracker explanation.
- Future improvements.
- LinkedIn description.

### `pose_landmarker_lite.task`

MediaPipe Pose Landmarker model file.

Purpose:

- Lets STIR detect full-body pose landmarks from webcam frames.
- Included so the app can run even if the model download is unavailable.
- The app can also download this file automatically if it is missing.

### `LICENSE`

MIT license file for open-source GitHub publishing.

### `.gitignore`

Tells Git which files not to upload.

Ignored files include:

- Python cache.
- Logs.
- Local SQLite databases.
- Local virtual environments.
- Secret files.

## Documentation Folder

### `docs/ARCHITECTURE.md`

Architecture explanation and Mermaid diagram.

Use it in GitHub to explain how authentication, Streamlit UI, camera processing, MediaPipe, coaching logic, and SQLite storage connect.

### `docs/DEMO_SCRIPT.md`

Short video script for explaining the project during a demo or portfolio presentation.

### `docs/PROJECT_FILES.md`

This file.

### `docs/N8N_AIRIA_SETUP.md`

Explains how to connect STIR R&Q to an n8n webhook workflow or Airia agent/API endpoint.

## Assets Folder

### `assets/architecture.png`

Generated architecture diagram image.

### `assets/stir_demo.mp4`

Generated demo video showing the app flow and architecture.

### `assets/demo_cover.png`

Generated cover image for the demo.

## Runtime Files Not Included

These are generated automatically and should not be uploaded:

- `stir.db`: local user/workout/sport/mind/habit database.
- `__pycache__/`: Python cache.
- `streamlit_stdout.log` and `streamlit_stderr.log`: local server logs.
