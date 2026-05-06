# STIR

STIR is a Python Streamlit all-round training platform with a sign-in landing page, logo-led dashboard, live pose detection, full-body skeleton overlay, rep counting, client profiling, athletic training, mind work, meditation, breathwork, recovery, habits, and a local SQLite database.

## Features

- Local email + password sign-in and sign-up screen.
- Individual client data separation by signed-in account.
- Main dashboard logo with a minimalist performance-band identity.
- Website-style top navigation for Analyzer, Program, Log, and Database.
- R&Q mode inside Analyzer with chat, microphone question input, always-on internet research, optional n8n/Airia webhook agents, and browser voice replies.
- Light and dark themes with matching typography, panels, controls, and contrast.
- Live webcam feed and uploaded video playback with MediaPipe Pose Landmarker.
- Full-body skeleton overlay drawn with OpenCV.
- Pick a workout day and STIR arranges that day's exercises in order.
- Training Focus selects only the workout day, split, and body-part specialization.
- Analyzer exercise includes the complete weekly exercise library plus one clean option per sport, such as `Cricket`, `Running`, or `Boxing / Combat`.
- Live metrics for reps, stage, movement angle or score, feedback, and duration.
- Uploaded workout videos play inside the analyzer and use the same rep-counting logic as the live camera.
- Minimal black and white dashboard UI.
- Customer profile with BMI, goal, mind goal, training level, sleep, soreness, energy, and injury notes.
- Personalized volume, intensity, recovery, and body-based suggestions.
- Analyzer modes for Workout, Mental, and R&Q.
- Full Monday to Sunday training program.
- Camera/video-counted reps auto-save to the local database as the analyzer counts.
- Local workout logging and correction for every listed exercise.
- Workout mode combines workout camera counting, full athletic ability analysis, day-by-day strength guidance, skill plans, and skill logging in one structured daily plan.
- Mental mode supports visible behavior analysis: stillness, posture, fidgeting, looking away, drowsiness cues, breathing rhythm proxy, and distraction posture.
- Original guided sessions, breathwork protocols, mood/stress logging, and habit tracking.
- SQLite database stored as `stir.db` in this project folder.
- Actual database tables for workout totals, skill sessions, mind sessions, and habits.
- Local weekly learning model that reads this week's client data and suggests next-week improvements.
- Data-backed R&Q answers that combine the signed-in user's database, profile, natural-language question signals, searched page snippets, source links, and optional automation-agent responses.
- Dedication and progress graphs from workout, sport, mind, and habit activity.
- CSV export from the local database.

## Tech Stack

- Python
- Streamlit
- OpenCV
- MediaPipe Tasks Pose Landmarker
- NumPy
- Pandas
- SQLite
- Requests
- SpeechRecognition

## Architecture Pipeline

1. Streamlit starts with local email sign-in or sign-up.
2. Streamlit captures customer profile, workout-day Training Focus, mind goal, and analyzer settings.
3. OpenCV reads webcam frames or uploaded video frames.
4. MediaPipe Pose Landmarker detects 33 full-body landmarks.
5. STIR draws the skeleton overlay directly on the frame.
6. Exercise-specific logic maps each program exercise to a movement pattern:
   - Push-up pattern.
   - Curl or pull pattern.
   - Squat, lunge, or leg pattern.
   - Shoulder press, raise, or fly pattern.
   - Hinge pattern.
   - Static hold pattern.
7. A state machine counts reps when the correct movement transition happens.
8. Camera/video-counted reps are saved and updated in the local SQLite database.
9. Analyzer modes create body, sport, mind, and recovery guidance from readiness and profile inputs.
10. Workout and Mental save sport sessions, meditation/breathwork sessions, stress/mood changes, habits, and camera-visible behavior analysis.
11. R&Q mode uses this week's signed-in client data, natural-language question signals, always-on live internet research, optional n8n/Airia webhooks, microphone transcription, and browser text-to-speech.
12. The top navigation shows Analyzer, Program, Log, and Database views.

## How To Run

This computer has Python 3.14 as the default, but MediaPipe is not available for that version yet. Use Python 3.13:

```powershell
cd C:\Users\login\Documents\Codex\2026-05-06\file-edit-view-window-help-stir
py -3.13 -m pip install -r requirements.txt
py -3.13 -m streamlit run app.py --server.port 8502
```

Then open:

```text
http://localhost:8502
```

The app downloads `pose_landmarker_lite.task` automatically the first time the analyzer starts.

## Local Database

STIR creates `stir.db` automatically in the project folder. The database stores:

- Customer name
- Training day
- Muscle block
- Exercise
- Sets
- Reps
- Weight
- Duration
- RPE
- BMI
- Readiness
- Suggestion
- Notes
- Source, so camera-counted entries and manual entries are separated
- Local password-protected user accounts
- User id on every workout, sport, mind, and habit row so each client sees only their own database records
- Sport sessions
- Mind sessions
- Habit logs

No Google Sheets, Apps Script, or external database is required.

## n8n / Airia Agent Option

R&Q works without n8n or Airia by using built-in web research. If you want an external automation agent, open Analyzer -> R&Q -> n8n / Airia automation agent and paste a POST webhook/API URL. STIR sends structured JSON and expects a text response or JSON with `answer`, `solution`, `response`, `reply`, `content`, `output`, or `result`.

See `docs/N8N_AIRIA_SETUP.md` for the setup shape.

## Weekly Program

- Monday: Chest + Triceps
- Tuesday: Back + Biceps
- Wednesday: Legs + Core
- Thursday: Shoulders + Triceps
- Friday: Back + Biceps Pull Strength Day
- Saturday: Chest + Shoulders
- Sunday: Core + Legs Light Recovery Strength

Every exercise in the program appears in the analyzer selector and workout logger.

## Coach Flow

- Choose Training Focus in the sidebar to set the workout day and body-part specialization.
- Choose workout movements or one sport from Analyzer exercise; STIR analyzes that sport's footwork, posture, rhythm, power, and control together.
- STIR recommends the next unfinished exercise and arranges strength work plus the selected sport's abilities in Today Arranged For You.
- Choose a mind goal for all-round development.
- The top navigation sits beside the logo: Analyzer, Program, Log, Database.
- The Analyzer view has modes:
  - Workout for exercise camera counting, full sport ability analysis, workout guidance, athletic drills inside the daily plan, and skill-session logging.
  - Mental for meditation, breathwork, focus, fatigue, drowsiness, and distraction behavior tracking.
  - R&Q for typed or recorded questions, always-on internet research, optional n8n/Airia webhook agents, personalized database-aware guidance, and spoken replies.
- The Program view shows order, target sets, sets done, reps done, and status.
- Workout gives live form feedback, saves camera-counted reps automatically, and saves sport drill work.
- Mental saves breathwork, guided sessions, mood/stress changes, habits, and camera-based behavior estimates.
- The Database view shows the signed-in client's saved tables from `stir.db`.

## Mental Tracker

Camera can estimate visible behavior only. It does not directly measure real focus, dopamine, memory, calmness, neuroplasticity, or exact mood.

Trackable or partly trackable modules:

- Meditation stillness tracker
- Deep work focus tracker
- Breathing rhythm detector
- Drowsiness and fatigue detector
- Posture and distraction monitor
- NSDR / Yoga Nidra stillness monitor
- Learning and listening attention monitor

## Future Improvements

- User authentication for multiple clients.
- Per-exercise progression charts.
- Coach admin dashboard.
- More precise camera models for machines and cable movements.
- Side-view calibration for deadlift, rows, and presses.
- Form scoring calibrated by body proportions and mobility.
- Multi-client profile switching.
- Audio playback for guided meditation and breathwork sessions.
- Charts for sport, mind, habit, and workout trends.

## LinkedIn Description

Built STIR, a minimal black and white AI training platform using Python, Streamlit, OpenCV, MediaPipe, Pandas, and SQLite. It detects full-body pose landmarks from a live webcam or uploaded video, counts workout reps, analyzes full sport ability from one clean selector option, arranges weekly strength work, adds meditation and breathwork, adapts guidance using BMI, sleep, soreness, energy, selected athletic focus, and training level, and stores workout, skill, mind, and habit history locally.
