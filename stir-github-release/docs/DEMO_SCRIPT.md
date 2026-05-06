# STIR Demo Video Script

Use this script for a portfolio, GitHub README video, or project presentation.

## 0:00 - Intro

STIR is an all-round AI training platform for body, sport, mind, and recovery.

It combines:

- Workout camera analysis.
- Sports drill coaching.
- Mind-state behavior tracking.
- Personalized readiness guidance.
- Local account-based databases.

## 0:15 - Login

The app starts with a clean sign-in screen.

Each client has their own email and password account.

All saved training records are separated by account.

## 0:30 - Dashboard

After login, the top navigation shows:

- AI Coach.
- Analyzer.
- Program.
- Log.
- Database.

The app also supports light and dark themes.

## 0:45 - AI Coach

AI Coach guides new clients through the app.

It includes chat, a voice guide, a weekly learning model, and dedication/progress graphs.

The model reads this week's data and suggests a better next week.

## 1:05 - Analyzer

The Analyzer has two modes:

- Workout + Sports Coach.
- Mind-State Tracker.

Workout + Sports Coach uses the shared camera panel for exercise analysis and combines it with sports drill planning.

## 1:30 - Workout Rep Counting

MediaPipe detects full-body landmarks.

OpenCV draws the skeleton.

STIR calculates joint angles and counts reps using movement state transitions.

## 1:50 - Sports Coach

Sports Coach supports sport-specific plans such as cricket, football, basketball, running, swimming, and combat sports.

Users can save drills, duration, intensity, notes, and suggestions.

## 2:10 - Mind-State Tracker

Mind-State Tracker does not claim to read the brain.

It estimates camera-visible behavior:

- Stillness.
- Posture.
- Looking away.
- Fidgeting.
- Drowsiness cues.
- Breathing rhythm proxy.

## 2:30 - Program

The Program view arranges the weekly split by day and shows progress for each exercise.

## 2:45 - Database

The Database view summarizes:

- Workout reps.
- Sport sessions.
- Mind sessions.
- Habit logs.

Every row is stored locally in SQLite and separated by user account.

## 3:05 - Closing

STIR is local-first, private, and expandable.

Future improvements could include charts, cloud sync, client admin dashboards, and more precise sport-specific camera models.
