# STIR Architecture

STIR is a local-first AI training platform built with Python, Streamlit, OpenCV, MediaPipe, Pandas, and SQLite.

## High-Level Flow

```mermaid
flowchart LR
    A["User signs in"] --> B["Streamlit UI"]
    B --> C["Profile and Training Focus"]
    B --> P["R&Q mode"]
    P --> R["Microphone question input"]
    P --> S["Live internet research links"]
    P --> T["Optional n8n/Airia webhook agent"]
    B --> D["Shared camera controls"]
    D --> E["OpenCV webcam frames"]
    E --> F["MediaPipe Pose Landmarker"]
    F --> G["33 body landmarks"]
    G --> H["Workout rep logic"]
    G --> I["Mind behavior estimates"]
    C --> J["Personalized coaching"]
    H --> K["Workout records"]
    I --> L["Mind records"]
    J --> M["Sports drill records"]
    K --> N["SQLite stir.db"]
    L --> N
    M --> N
    B --> O["Program, Log, Database views"]
    N --> O
    N --> P
    P --> Q["Weekly ML suggestions and charts"]
```

## Main Components

## 1. Authentication

STIR uses local email/password accounts.

- Passwords are salted and hashed with PBKDF2-HMAC-SHA256.
- Every saved workout, sport, mind, and habit row includes `user_id`.
- When a user signs in, the app only fetches that user's rows.

## 2. Streamlit Interface

The UI has:

- Sign-in and sign-up screen.
- Performance-band style STIR logo.
- Website-style top navigation.
- Light and dark themes.
- Analyzer, Program, Log, and Database views.
- Training Focus selector that combines workout day and sport specialization.

## 3. Shared Camera Analyzer

The camera is shared by workout and sports coaching.

Flow:

1. OpenCV reads webcam frames.
2. Frames are converted to RGB.
3. MediaPipe detects pose landmarks.
4. STIR draws a skeleton overlay.
5. Exercise logic counts reps or estimates visible behavior.

## 4. Workout Coach

The workout coach uses joint angles and body landmarks.

Examples:

- Curl and pull patterns use shoulder-elbow-wrist angle.
- Squat and leg patterns use hip-knee-ankle angle.
- Hinge patterns use shoulder-hip-knee angle.
- Shoulder raise and press patterns use hip-shoulder-wrist angle.
- Jumping jacks use wrist height and ankle spread.

## 5. Integrated Sports Coach

Sport drills are integrated into Workout mode's Today Arranged For You table instead of being a separate mode. Drill plans include:

- General athletic training.
- Cricket.
- Football / soccer.
- Basketball.
- Tennis / badminton.
- Running.
- Swimming.
- Boxing / combat.

Sport sessions are saved locally with:

- Sport.
- Drill.
- Duration.
- Intensity.
- Suggestion.
- Notes.

## 6. Mind-State Tracker

The mind tracker estimates camera-visible behavior only.

It can estimate:

- Stillness.
- Posture.
- Fidgeting/restlessness.
- Looking away.
- Drowsiness/fatigue cues.
- Breathing rhythm proxy.
- Possible phone-distraction posture.

It cannot directly measure:

- Brain activity.
- Dopamine.
- Real focus.
- Memory improvement.
- Inner calmness.
- Neuroplasticity.
- Exact mood.

## 7. Local Database

SQLite stores all local data in `stir.db`.

Tables:

- `users`
- `workout_logs`
- `sports_logs`
- `mind_logs`
- `habit_logs`

The `.gitignore` excludes `stir.db` because it is a private runtime database.

## 8. R&Q And Weekly Learning Model

R&Q is an Analyzer mode that searches the question topic, reads the signed-in client's local data, and returns a personalized solution.

It includes:

- Guided onboarding.
- Chat-style coaching answers.
- Microphone question recording and transcription.
- Deep internet research links.
- Optional n8n/Airia webhook agent calls.
- Browser speech voice replies.
- Weekly dedication score.
- Progress score.
- Next-week target prediction.
- Suggestions based on this week's workout, sports, mind, and habit records.

The local learning model is intentionally lightweight:

1. It reads the signed-in user's current week rows.
2. It calculates daily dedication and progress scores.
3. It fits a simple linear trend with NumPy.
4. It predicts a practical next-week target.
5. It combines local data, question signals, and source links into personalized suggestions for training, sport work, mind work, recovery, and habits.
