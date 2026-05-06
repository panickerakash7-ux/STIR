from __future__ import annotations

import csv
import hashlib
import html
import hmac
import json
import re
import io
import math
import secrets
import sqlite3
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

try:
    import speech_recognition as sr

    SPEECH_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - shown only when voice input is used.
    sr = None
    SPEECH_IMPORT_ERROR = exc

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    MEDIAPIPE_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - shown in the Streamlit UI.
    mp = None
    python = None
    vision = None
    MEDIAPIPE_IMPORT_ERROR = exc


APP_NAME = "STIR"
APP_SUBTITLE = ""
MODEL_PATH = Path(__file__).with_name("pose_landmarker_lite.task")
DB_PATH = Path(__file__).with_name("stir.db")
MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
)

TRUSTED_COACH_SOURCES: dict[str, list[dict[str, str]]] = {
    "plan": [
        {
            "title": "CDC adult activity guidelines",
            "url": "https://www.cdc.gov/physical-activity-basics/guidelines/adults.html",
            "snippet": "CDC summarizes weekly aerobic work plus two days of muscle-strengthening activity for adults.",
        },
        {
            "title": "ACSM resistance training position stand",
            "url": "https://www.acsm.org/wp-content/uploads/2026/03/Resistance-Training-Position-Stand-infographic.pdf",
            "snippet": "ACSM highlights progressive resistance training variables such as sets, load, effort, and frequency.",
        },
    ],
    "recovery": [
        {
            "title": "AASM adult sleep recommendation",
            "url": "https://aasm.org/seven-or-more-hours-of-sleep-per-night-a-health-necessity-for-adults/",
            "snippet": "AASM and the Sleep Research Society recommend seven or more hours of sleep for healthy adults.",
        },
        {
            "title": "ACSM resistance training position stand",
            "url": "https://www.acsm.org/wp-content/uploads/2026/03/Resistance-Training-Position-Stand-infographic.pdf",
            "snippet": "ACSM frames training prescription around load, volume, effort, progression, and recovery tolerance.",
        },
    ],
    "mind": [
        {
            "title": "NIH NCCIH meditation overview",
            "url": "https://www.nccih.nih.gov/health/meditation/overview.htm",
            "snippet": "NCCIH reviews meditation and mindfulness evidence for stress, anxiety, and mental health symptoms.",
        },
        {
            "title": "NIH NCCIH stress overview",
            "url": "https://www.nccih.nih.gov/health/stress",
            "snippet": "NCCIH summarizes mind-body practices such as meditation, yoga, and relaxation approaches for stress.",
        },
    ],
    "sport": [
        {
            "title": "CDC adult activity guidelines",
            "url": "https://www.cdc.gov/physical-activity-basics/guidelines/adults.html",
            "snippet": "CDC separates aerobic conditioning and muscle-strengthening, which supports all-round sports training.",
        },
        {
            "title": "ACSM resistance training position stand",
            "url": "https://www.acsm.org/wp-content/uploads/2026/03/Resistance-Training-Position-Stand-infographic.pdf",
            "snippet": "ACSM supports progressing resistance training through measurable prescription variables.",
        },
    ],
    "nutrition": [
        {
            "title": "ISSN protein and exercise position stand",
            "url": "https://jissn.biomedcentral.com/articles/10.1186/s12970-017-0177-8",
            "snippet": "ISSN reviews protein intake needs for exercising people and resistance-training adaptations.",
        },
        {
            "title": "CDC adult activity guidelines",
            "url": "https://www.cdc.gov/physical-activity-basics/guidelines/adults.html",
            "snippet": "CDC guidance helps pair nutrition goals with regular aerobic and muscle-strengthening activity.",
        },
    ],
    "camera": [
        {
            "title": "MediaPipe Pose Landmarker guide",
            "url": "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker",
            "snippet": "MediaPipe Pose Landmarker estimates visible body landmarks for pose and movement analysis.",
        }
    ],
}


LANDMARK_NAMES = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}


POSE_CONNECTIONS = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
    (27, 29),
    (29, 31),
    (28, 30),
    (30, 32),
    (15, 17),
    (17, 19),
    (19, 21),
    (15, 21),
    (16, 18),
    (18, 20),
    (20, 22),
    (16, 22),
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
)


WORKOUT_PLAN: dict[str, dict[str, list[str]]] = {
    "Monday - Chest + Triceps": {
        "Chest": [
            "Pushups (50)",
            "Dumbbell Bench Press",
            "Incline Dumbbell Press",
            "Decline Dumbbell Press",
            "Machine Chest Press",
            "Incline Chest Press Machine",
            "Decline Chest Press Machine",
            "Pec Deck (Machine Fly)",
            "Cable Crossover",
            "Cable Low-to-High Fly",
            "Dumbbell Incline Fly",
        ],
        "Triceps": ["Cable Triceps Pushdown"],
    },
    "Tuesday - Back + Biceps": {
        "Back": [
            "Deadlift (200 kg)",
            "Pullups (27)",
            "Bent Over Row",
            "Barbell Row",
            "Single Arm Dumbbell Row",
            "Seated Cable Row",
            "Machine Row",
            "Plate Loaded Lat Pulldown",
            "Lat Pulldown Machine",
            "Cable Straight-Arm Pulldown",
            "Back Extension",
            "Dead Hang (2 min)",
        ],
        "Biceps": [
            "Bar Underhand Bent-Over Row",
            "Standing Bicep Curl",
            "Dumbbell Bicep Curl",
            "Hammer Curl",
            "Machine Preacher Curl",
            "Preacher Curl",
            "Barbell Half Curl",
        ],
    },
    "Wednesday - Legs + Core": {
        "Legs": [
            "Barbell Squat",
            "Lunges",
            "Leg Press Machine",
            "Bodyweight Squats (100)",
            "Leg Extension Machine",
            "Seated or Lying Leg Curl Machine",
            "Seated Calf Raise Machine",
        ],
        "Core": ["Plank (10 min)"],
    },
    "Thursday - Shoulders + Triceps": {
        "Shoulders": [
            "Barbell Shoulder Press",
            "Arnold Press",
            "Dumbbell Shoulder Press",
            "Machine Shoulder Press",
            "Bar Upright Row",
            "Lateral Raise",
            "Lateral Raise Machine",
            "Front Raise",
            "Rear Delt Fly",
            "Cable Face Pull",
            "Dumbbell Shrug",
        ],
        "Triceps": ["Cable Triceps Pushdown"],
    },
    "Friday - Back + Biceps (Pull Strength Day)": {
        "Back": [
            "Pullups",
            "Bent Over Row",
            "Lat Pulldown Machine",
            "Seated Cable Row",
            "Machine Row",
            "Cable Straight-Arm Pulldown",
            "Back Extension",
            "Dead Hang",
        ],
        "Biceps": [
            "Dumbbell Bicep Curl",
            "Hammer Curl",
            "Machine Preacher Curl",
            "Preacher Curl",
            "Barbell Half Curl",
        ],
    },
    "Saturday - Chest + Shoulders": {
        "Chest": [
            "Dumbbell Bench Press",
            "Incline Dumbbell Press",
            "Machine Chest Press",
            "Pec Deck",
            "Cable Crossover",
            "Dumbbell Incline Fly",
        ],
        "Shoulders": [
            "Arnold Press",
            "Dumbbell Shoulder Press",
            "Lateral Raise",
            "Front Raise",
            "Rear Delt Fly",
        ],
    },
    "Sunday - Core + Legs (Light / Recovery Strength)": {
        "Core": ["Plank", "Dead Hang"],
        "Legs": ["Bodyweight Squats", "Lunges", "Leg Curl Machine", "Calf Raise Machine"],
    },
}


DAY_NOTES = {
    "Monday - Chest + Triceps": "Hard compound pushing first.",
    "Friday - Back + Biceps (Pull Strength Day)": "Pull strength focus.",
    "Sunday - Core + Legs (Light / Recovery Strength)": "Light recovery strength.",
}


BASE_ANALYZER_EXERCISES = ["Bicep Curl", "Squat", "Push-up", "Jumping Jack"]

ANALYZER_MODES = ["Workout", "Mental", "R&Q"]

MIND_ACTIVITIES: dict[str, dict[str, str]] = {
    "Meditation": {
        "camera": "Yes",
        "tracks": "Stillness, posture, fidgeting, face visibility, eye-open proxy.",
    },
    "Breathwork": {
        "camera": "Partly",
        "tracks": "Chest and shoulder motion rhythm, posture, breathing consistency proxy.",
    },
    "Focus / deep work": {
        "camera": "Partly",
        "tracks": "Face direction, looking away, posture, stillness, possible phone-distraction posture.",
    },
    "NSDR / Yoga Nidra": {
        "camera": "Partly",
        "tracks": "Lying/rest posture, movement reduction, stillness, restlessness.",
    },
    "Stress control": {
        "camera": "Weakly",
        "tracks": "Fidgeting, restlessness, head movement, hand movement.",
    },
    "Screen fatigue": {
        "camera": "Partly",
        "tracks": "Eye-open proxy, face direction, head droop, rubbing-eye proxy.",
    },
    "Sleep restlessness": {
        "camera": "Partly",
        "tracks": "Body movement, tossing proxy, posture changes, restlessness.",
    },
    "Listening attentively": {
        "camera": "Partly",
        "tracks": "Face direction, head nods, stillness, posture.",
    },
    "Learning / studying": {
        "camera": "Partly",
        "tracks": "Time on task, looking away, distraction breaks, posture.",
    },
}

MIND_LIMITATIONS = [
    {"Brain activity": "Memory improvement", "Why not": "Needs tests, not camera."},
    {"Brain activity": "Dopamine level", "Why not": "Needs biological measurement."},
    {"Brain activity": "Real focus level", "Why not": "Camera can only estimate visible behavior."},
    {"Brain activity": "Calmness inside mind", "Why not": "Camera sees behavior only."},
    {"Brain activity": "Neuroplasticity", "Why not": "Cannot be seen directly."},
    {"Brain activity": "Mood / emotion accuracy", "Why not": "Camera-based emotion detection is unreliable."},
]


SPORT_PROGRAMS: dict[str, dict[str, Any]] = {
    "General athletic": {
        "focus": "Balanced speed, strength, mobility, and conditioning.",
        "drills": [
            ("Dynamic warmup", "8 min", "Open hips, ankles, shoulders, and spine before skill work."),
            ("Acceleration starts", "6 x 15 m", "Explode for the first 3 steps, then relax into speed."),
            ("Lateral shuffle to sprint", "5 each side", "Stay low, push from the outside foot, then accelerate."),
            ("Tempo conditioning", "10 x 40 sec", "Work smooth, recover 40 sec, keep breathing controlled."),
            ("Mobility cooldown", "8 min", "Use slow hip flexor, hamstring, calf, and thoracic work."),
        ],
    },
    "Cricket": {
        "focus": "Running between wickets, throwing power, batting stability, and shoulder durability.",
        "drills": [
            ("Sprint between wickets", "8 x 17.68 m", "Turn low, touch the line, and accelerate out."),
            ("Medicine ball rotational throw", "4 x 8", "Rotate through hips and trunk before the arms."),
            ("Batting footwork shadow", "5 x 45 sec", "Step decisively forward, back, and across with balance."),
            ("Overhead band external rotation", "3 x 15", "Keep elbow position fixed and move slowly."),
            ("Catcher reaction drops", "4 x 10", "Track the ball early and keep hands soft."),
        ],
    },
    "Football / Soccer": {
        "focus": "Acceleration, agility, repeated sprint ability, hip mobility, and single-leg strength.",
        "drills": [
            ("Ball mastery touches", "6 min", "Use inside, outside, sole, and laces with quick feet."),
            ("5-10-5 shuttle", "6 rounds", "Plant cleanly and keep chest over hips."),
            ("Single-leg Romanian deadlift", "3 x 10 each", "Own balance before adding load."),
            ("Repeated sprint intervals", "10 x 20 m", "Walk back recovery, keep every sprint sharp."),
            ("Adductor side plank", "3 x 20 sec", "Build groin resilience without rushing."),
        ],
    },
    "Basketball": {
        "focus": "Vertical power, deceleration, ankle stiffness, lateral defense, and shooting stamina.",
        "drills": [
            ("Pogo jumps", "4 x 20", "Bounce tall from the ankles with quiet landings."),
            ("Closeout to slide", "6 each side", "Sprint, chop feet, then slide without crossing."),
            ("Depth landing", "4 x 5", "Stick the landing with knees aligned."),
            ("Form shooting fatigue block", "5 x 60 sec", "Hold mechanics while heart rate rises."),
            ("Calf isometric hold", "3 x 30 sec", "Stay high on the forefoot and breathe."),
        ],
    },
    "Tennis / Badminton": {
        "focus": "Court movement, shoulder control, split-step rhythm, rotation, and tendon care.",
        "drills": [
            ("Split-step reaction", "6 x 30 sec", "Land light and move on the cue."),
            ("Four-corner footwork", "5 rounds", "Recover to center after every corner."),
            ("Cable or band woodchop", "3 x 12 each", "Rotate through the trunk, not the lower back."),
            ("Wrist pronation control", "3 x 15", "Move slowly through the forearm."),
            ("Calf and Achilles eccentrics", "3 x 12", "Lower for 3 seconds each rep."),
        ],
    },
    "Running": {
        "focus": "Aerobic base, stride mechanics, lower-leg resilience, and pacing control.",
        "drills": [
            ("Easy run", "20-40 min", "Stay conversational and relaxed."),
            ("A-skips", "4 x 20 m", "Tall posture, quick ground contact."),
            ("Strides", "6 x 80 m", "Fast but smooth, full walk-back recovery."),
            ("Tibialis raises", "3 x 20", "Strengthen the front of the shin."),
            ("Box breathing cooldown", "5 min", "Shift down before ending the session."),
        ],
    },
    "Swimming": {
        "focus": "Shoulder endurance, core line, hip mobility, and breathing rhythm.",
        "drills": [
            ("Streamline hold", "5 x 20 sec", "Stack ribs and pelvis, reach long."),
            ("Band lat pulldown", "3 x 15", "Pull from the back without shrugging."),
            ("Dead bug", "3 x 10 each", "Keep lower back controlled."),
            ("Thoracic rotation", "3 x 8 each", "Rotate smoothly without forcing range."),
            ("Long exhale breathing", "6 min", "Exhale longer than inhale to build calm control."),
        ],
    },
    "Boxing / Combat": {
        "focus": "Footwork, neck and trunk control, shoulder endurance, and repeat power.",
        "drills": [
            ("Jump rope", "6 x 2 min", "Stay light, breathe through the nose when possible."),
            ("Shadow boxing rounds", "4 x 3 min", "Move after every combination."),
            ("Anti-rotation press", "3 x 12 each", "Resist twisting and keep ribs down."),
            ("Med ball slam", "5 x 6", "Explode, reset fully, and keep technique clean."),
            ("Downshift breathing", "5 min", "Bring heart rate down before stretching."),
        ],
    },
}


MIND_SESSIONS: dict[str, dict[str, str]] = {
    "Focus reset": {
        "duration": "5 min",
        "goal": "Sharpen attention before study, work, or training.",
        "steps": "Sit tall. Inhale for 4, exhale for 6. When the mind wanders, label it thinking and return to breath.",
    },
    "Stress downshift": {
        "duration": "7 min",
        "goal": "Reduce physical tension and slow the nervous system.",
        "steps": "Relax the jaw, drop the shoulders, breathe into the ribs, and scan from forehead to feet.",
    },
    "Pre-workout priming": {
        "duration": "4 min",
        "goal": "Enter the session with calm aggression and clean intent.",
        "steps": "Visualize the first exercise, rehearse perfect reps, and repeat one short cue for today's lift or sport.",
    },
    "Sleep wind-down": {
        "duration": "10 min",
        "goal": "Prepare for sleep and recovery.",
        "steps": "Dim lights, breathe slowly, release each muscle group, and keep attention below the neck.",
    },
    "Confidence builder": {
        "duration": "3 min",
        "goal": "Build a steady mindset before performance.",
        "steps": "Recall one hard thing you completed, name one strength, and choose one controllable action.",
    },
}


BREATHWORK_PROTOCOLS: dict[str, dict[str, Any]] = {
    "Box breathing": {
        "pattern": [("Inhale", 4), ("Hold", 4), ("Exhale", 4), ("Hold", 4)],
        "best_for": "Focus, composure, pre-performance nerves.",
    },
    "Physiological sigh": {
        "pattern": [("Inhale", 2), ("Top-up inhale", 1), ("Long exhale", 6)],
        "best_for": "Fast stress relief and recovery between hard sets.",
    },
    "Extended exhale": {
        "pattern": [("Inhale", 4), ("Exhale", 8)],
        "best_for": "Sleep wind-down and lowering arousal after training.",
    },
    "Energizing cadence": {
        "pattern": [("Inhale", 3), ("Exhale", 3)],
        "best_for": "Warmups, low-energy days, and morning activation.",
    },
}


HABIT_OPTIONS = [
    "Workout completed",
    "Meditation",
    "Breathwork",
    "Mobility",
    "Steps / cardio",
    "Protein target",
    "Hydration",
    "Sleep routine",
    "Journal",
]


def sport_exercise_label(sport: str, drill: str | None = None) -> str:
    return sport


def is_sport_exercise(exercise_name: str) -> bool:
    return display_exercise_name(exercise_name) in SPORT_PROGRAMS


def parse_sport_exercise(exercise_name: str) -> tuple[str, str] | None:
    clean_name = display_exercise_name(exercise_name)
    if clean_name in SPORT_PROGRAMS:
        return clean_name, f"{clean_name} full ability analyzer"
    if not is_sport_exercise(exercise_name):
        return None
    return None


def sport_exercise_options() -> list[str]:
    return list(SPORT_PROGRAMS.keys())


def sport_for_exercise(exercise_name: str, fallback: str | None = None) -> str:
    parsed = parse_sport_exercise(exercise_name)
    if parsed:
        return parsed[0]
    if fallback in SPORT_PROGRAMS:
        return str(fallback)
    return default_primary_sport()


def sport_drill_for_exercise(exercise_name: str) -> str:
    parsed = parse_sport_exercise(exercise_name)
    if parsed:
        return parsed[1]
    return exercise_name


def sport_ability_summary(sport: str) -> str:
    drills = [drill for drill, _, _ in SPORT_PROGRAMS[sport]["drills"]]
    return ", ".join(drills[:5])


def all_analyzer_exercises() -> list[str]:
    exercises: list[str] = []
    for day in WORKOUT_PLAN.values():
        for exercise_list in day.values():
            exercises.extend(exercise_list)
    exercises.extend(BASE_ANALYZER_EXERCISES)
    exercises.extend(sport_exercise_options())
    return list(dict.fromkeys(exercises))


def analyzer_exercises_for_day(day_key: str, show_full_library: bool) -> list[str]:
    strength_exercises = all_analyzer_exercises() if show_full_library else exercise_options_for_day(day_key)
    return list(dict.fromkeys([*strength_exercises, *sport_exercise_options()]))


def set_page_style() -> None:
    st.set_page_config(page_title="STIR", layout="wide")
    theme = "Light" if st.session_state.get("light_mode", False) else "Dark"
    if theme == "Light":
        bg = "#f7f6f1"
        panel = "#ffffff"
        panel_soft = "#f0efe8"
        text = "#111111"
        muted = "#67635b"
        line = "#d8d5ca"
        line_strong = "#111111"
        button_bg = "#111111"
        button_text = "#ffffff"
        sidebar_bg = "#fbfaf5"
    else:
        bg = "#050505"
        panel = "#0c0c0c"
        panel_soft = "#111111"
        text = "#f5f5f5"
        muted = "#a6a6a6"
        line = "#2a2a2a"
        line_strong = "#e8e8e8"
        button_bg = "#f5f5f5"
        button_text = "#050505"
        sidebar_bg = "#080808"

    css = """
        <style>
        :root {
            --bg: __BG__;
            --panel: __PANEL__;
            --panel-soft: __PANEL_SOFT__;
            --text: __TEXT__;
            --muted: __MUTED__;
            --line: __LINE__;
            --line-strong: __LINE_STRONG__;
            --button-bg: __BUTTON_BG__;
            --button-text: __BUTTON_TEXT__;
            --sidebar-bg: __SIDEBAR_BG__;
        }
        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            letter-spacing: 0;
            color: var(--text);
        }
        .stApp {
            background: var(--bg);
            color: var(--text);
        }
        .stApp,
        .stApp p,
        .stApp span,
        .stApp label,
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4,
        .stApp h5,
        .stApp h6,
        .stMarkdown,
        .stCaptionContainer,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricDelta"],
        [data-testid="stWidgetLabel"],
        [data-testid="stText"] {
            color: var(--text) !important;
        }
        [data-testid="stCaptionContainer"],
        .stCaptionContainer,
        small {
            color: var(--muted) !important;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }
        [data-testid="stSidebar"] {
            background: var(--sidebar-bg);
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] * {
            color: var(--text);
        }
        .main-header {
            border-bottom: 1px solid var(--line);
            padding-bottom: 1rem;
            margin-bottom: 1.25rem;
        }
        .brand-row {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        .header-actions {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: .6rem;
            flex-wrap: wrap;
        }
        .stir-logo {
            display: block;
            flex: 0 0 auto;
        }
        .brand {
            color: var(--text);
            font-size: clamp(2.4rem, 5vw, 5.25rem);
            font-weight: 850;
            line-height: 0.9;
            letter-spacing: 0;
            margin: 0;
        }
        .subtitle {
            color: var(--muted);
            font-size: 1rem;
            margin-top: .65rem;
        }
        .pill {
            border: 1px solid var(--line-strong);
            border-radius: 999px;
            color: var(--text);
            padding: .45rem .85rem;
            font-size: .78rem;
            text-transform: uppercase;
            letter-spacing: .08em;
            white-space: nowrap;
        }
        .auth-shell {
            max-width: 640px;
            margin: 3.5rem auto 1.4rem;
            text-align: center;
        }
        .auth-logo {
            display: flex;
            justify-content: center;
            margin-bottom: 1rem;
        }
        .auth-brand {
            color: var(--text);
            font-size: 4.5rem;
            line-height: .9;
            font-weight: 850;
            letter-spacing: 0;
        }
        .auth-title {
            color: var(--text);
            font-size: 1.4rem;
            font-weight: 720;
            margin-top: 1rem;
        }
        .auth-copy {
            color: var(--muted);
            line-height: 1.55;
            margin: .65rem auto 0;
            max-width: 460px;
        }
        .section-label {
            color: var(--muted);
            font-size: .78rem;
            text-transform: uppercase;
            letter-spacing: .12em;
            margin: 1.25rem 0 .65rem;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .8rem;
            margin-bottom: 1rem;
        }
        .metric-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            min-height: 118px;
        }
        .metric-label {
            color: var(--muted);
            font-size: .76rem;
            text-transform: uppercase;
            letter-spacing: .1em;
        }
        .metric-value {
            color: var(--text);
            font-size: 1.85rem;
            line-height: 1.1;
            font-weight: 760;
            margin-top: .55rem;
            overflow-wrap: anywhere;
        }
        .metric-help {
            color: var(--muted);
            font-size: .82rem;
            margin-top: .55rem;
            line-height: 1.45;
        }
        .panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
        }
        .webcam-frame {
            background: #000;
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
            min-height: 420px;
        }
        .feedback-panel {
            background: var(--panel-soft);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            min-height: 160px;
        }
        .feedback-title {
            color: var(--text);
            font-size: 1.05rem;
            font-weight: 720;
            margin-bottom: .55rem;
        }
        .feedback-text {
            color: var(--muted);
            line-height: 1.55;
        }
        .plan-row {
            border-bottom: 1px solid var(--line);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: .55rem 0;
        }
        .plan-row:last-child {
            border-bottom: 0;
        }
        .plan-name {
            color: var(--text);
            font-weight: 620;
        }
        .plan-muscle {
            color: var(--muted);
            font-size: .82rem;
        }
        .stButton>button, .stDownloadButton>button {
            background: var(--button-bg);
            color: var(--button-text);
            border: 1px solid var(--button-bg);
            border-radius: 8px;
            font-weight: 720;
            min-height: 2.65rem;
        }
        .stButton>button:hover, .stDownloadButton>button:hover {
            background: var(--bg);
            color: var(--text);
            border-color: var(--line-strong);
        }
        .stRadio [role="radiogroup"] {
            gap: .35rem;
        }
        .stRadio label {
            color: var(--text);
        }
        .stRadio p,
        .stCheckbox p,
        .stToggle p {
            color: var(--text) !important;
        }
        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: .75rem;
        }
        div[data-testid="stMetric"] label {
            color: var(--muted);
        }
        .stTabs [data-baseweb="tab-list"] {
            border-bottom: 1px solid var(--line);
            gap: .35rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: .75rem 1rem;
        }
        .stTabs [aria-selected="true"] {
            background: var(--button-bg);
            color: var(--button-text);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 8px;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        textarea,
        [data-baseweb="select"] > div {
            background: var(--panel);
            color: var(--text);
            border-color: var(--line);
        }
        [data-testid="stSlider"] [role="slider"] {
            background: var(--button-bg);
        }
        hr {
            border-color: var(--line);
        }
        @media (max-width: 900px) {
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 560px) {
            .metric-grid {
                grid-template-columns: 1fr;
            }
            .brand {
                font-size: 3rem;
            }
        }
        </style>
    """
    css = (
        css.replace("__BG__", bg)
        .replace("__PANEL__", panel)
        .replace("__PANEL_SOFT__", panel_soft)
        .replace("__TEXT__", text)
        .replace("__MUTED__", muted)
        .replace("__LINE__", line)
        .replace("__LINE_STRONG__", line_strong)
        .replace("__BUTTON_BG__", button_bg)
        .replace("__BUTTON_TEXT__", button_text)
        .replace("__SIDEBAR_BG__", sidebar_bg)
    )
    st.markdown(css, unsafe_allow_html=True)


def initialize_state() -> None:
    defaults = {
        "reps": 0,
        "stage": "Ready",
        "angle": 0.0,
        "feedback": "Step into frame and keep the full body visible.",
        "logs": fetch_logs(),
        "session_started_at": time.time(),
        "database_status": f"Connected to {DB_PATH.name}",
        "active_day": default_day_key(),
        "primary_sport": default_primary_sport(),
        "camera_log_id": None,
        "camera_session_key": "",
        "last_auto_saved_reps": 0,
        "last_exercise": "",
        "mind_prev_points": None,
        "mind_motion_history": [],
        "mind_breath_history": [],
        "mind_metrics": {},
        "mind_activity": "Focus / deep work",
        "authenticated": False,
        "user_email": "",
        "user_name": "",
        "user_id": None,
        "light_mode": False,
        "active_page": "Analyzer",
        "auth_notice": "",
        "show_signup": False,
        "auth_switch_counter": 0,
        "coach_chat": [],
        "coach_question": "",
        "coach_use_internet": True,
        "coach_auto_speak": False,
        "coach_latest_reply_id": 0,
        "coach_spoken_reply_id": 0,
        "coach_use_agent_webhooks": False,
        "coach_n8n_webhook_url": "",
        "coach_airia_webhook_url": "",
        "coach_agent_token": "",
        "coach_search_depth": "Deep",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def default_day_key() -> str:
    today = datetime.now().strftime("%A")
    for key in WORKOUT_PLAN:
        if key.startswith(today):
            return key
    return next(iter(WORKOUT_PLAN))


def default_primary_sport() -> str:
    return next(iter(SPORT_PROGRAMS))


def day_specialization(day_key: str) -> str:
    text = day_key.lower()
    if "chest" in text and "triceps" in text:
        return "upper-body power and pushing strength"
    if "back" in text and "biceps" in text:
        return "pulling strength, grip, posture, and upper-back control"
    if "legs" in text and "core" in text:
        return "lower-body force, balance, bracing, and movement base"
    if "shoulders" in text and "triceps" in text:
        return "overhead strength, shoulder control, and pressing endurance"
    if "chest" in text and "shoulders" in text:
        return "pressing volume, shoulder stability, and upper-body endurance"
    if "recovery" in text:
        return "light movement, tissue quality, core control, and recovery"
    return "full-body strength and athletic readiness"


def training_focus_label(day_key: str) -> str:
    day_name = day_key.split(" - ", 1)[0]
    split = day_key.split(" - ", 1)[1] if " - " in day_key else day_key
    return f"{day_name} | {split} | {day_specialization(day_key)}"


def training_focus_options() -> list[tuple[str, str]]:
    return [(training_focus_label(day_key), day_key) for day_key in WORKOUT_PLAN]


def parse_training_focus(label: str) -> str:
    for option_label, day_key in training_focus_options():
        if option_label == label:
            return day_key
    return default_day_key()


def reset_analyzer() -> None:
    st.session_state.reps = 0
    st.session_state.stage = "Ready"
    st.session_state.angle = 0.0
    st.session_state.feedback = "Analyzer reset. Start with controlled form."
    st.session_state.session_started_at = time.time()
    st.session_state.camera_log_id = None
    st.session_state.camera_session_key = ""
    st.session_state.last_auto_saved_reps = 0
    st.session_state.mind_prev_points = None
    st.session_state.mind_motion_history = []
    st.session_state.mind_breath_history = []
    st.session_state.mind_metrics = {}


def readable_duration(started_at: float) -> str:
    seconds = max(0, int(time.time() - started_at))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    if height_cm <= 0:
        return 0.0
    height_m = height_cm / 100
    return weight_kg / (height_m * height_m)


def bmi_label(bmi: float) -> str:
    if bmi <= 0:
        return "Unknown"
    if bmi < 18.5:
        return "Lean / underweight"
    if bmi < 25:
        return "Healthy range"
    if bmi < 30:
        return "Elevated"
    return "High"


def readiness_score(sleep_hours: float, soreness: int, energy: int) -> int:
    sleep_score = min(40, max(0, int((sleep_hours / 8) * 40)))
    energy_score = min(35, max(0, int((energy / 10) * 35)))
    soreness_score = min(25, max(0, int(((10 - soreness) / 10) * 25)))
    return sleep_score + energy_score + soreness_score


def readiness_label(score: int) -> str:
    if score >= 78:
        return "Ready"
    if score >= 55:
        return "Moderate"
    return "Recover"


def build_personalized_guidance(
    bmi: float,
    goal: str,
    experience: str,
    sleep_hours: float,
    soreness: int,
    energy: int,
    injury_notes: str,
) -> dict[str, str]:
    score = readiness_score(sleep_hours, soreness, energy)
    volume = {"Beginner": "2 working sets", "Intermediate": "3 working sets", "Advanced": "3-4 working sets"}[
        experience
    ]
    intensity = "Keep 2 reps in reserve on most sets."
    recovery = "Normal training is fine today."

    if score < 55:
        volume = "1-2 lighter sets"
        intensity = "Avoid max effort. Use slow reps, easy loads, and longer rests."
        recovery = "Prioritize sleep, hydration, mobility, and a lighter session."
    elif score < 78:
        intensity = "Use moderate loads and stop before form breaks."
        recovery = "Warm up longer and reduce the heaviest set if joints feel stiff."

    if goal == "Fat loss":
        priority = "Use shorter rests, steady volume, and finish with low-impact conditioning."
    elif goal == "Muscle gain":
        priority = "Progress one variable: reps, load, range, or control."
    elif goal == "Strength":
        priority = "Keep compound lifts first and rest 2-3 minutes on heavy sets."
    else:
        priority = "Balance strength work with clean movement quality."

    if bmi >= 30:
        impact = "Favor controlled tempo, machines, cycling, walking, and joint-friendly warmups."
    elif bmi < 18.5:
        impact = "Keep conditioning modest and focus on strength plus enough calories."
    else:
        impact = "Use the full plan with form-led progression."

    if injury_notes.strip():
        recovery = f"{recovery} Watch the noted limitation: {injury_notes.strip()}."

    return {
        "readiness": f"{score}/100 - {readiness_label(score)}",
        "volume": volume,
        "intensity": intensity,
        "priority": priority,
        "body_note": impact,
        "recovery": recovery,
    }


def plan_rows(day_key: str) -> list[dict[str, str]]:
    rows = []
    for muscle, exercises in WORKOUT_PLAN[day_key].items():
        for exercise in exercises:
            rows.append({"Block": muscle, "Exercise": exercise})
    return rows


def exercise_options_for_day(day_key: str) -> list[str]:
    return [row["Exercise"] for row in plan_rows(day_key)]


def display_exercise_name(exercise_name: str) -> str:
    if exercise_name.endswith(" camera count)"):
        return exercise_name.rsplit(" (", 1)[0]
    return exercise_name


def block_for_exercise(day_key: str, exercise_name: str) -> str:
    clean_name = display_exercise_name(exercise_name)
    parsed = parse_sport_exercise(clean_name)
    if parsed:
        return parsed[0]
    for row in plan_rows(day_key):
        if row["Exercise"] == clean_name:
            return row["Block"]
    return ""


def target_sets_for_profile(experience: str, readiness: str) -> int:
    if readiness.endswith("Recover"):
        return 2
    if experience == "Beginner":
        return 2
    if experience == "Advanced":
        return 4
    return 3


def exercise_cue(exercise_name: str) -> str:
    mode = infer_camera_exercise(exercise_name)
    parsed = parse_sport_exercise(exercise_name)
    if parsed:
        sport, _ = parsed
        return f"{sport}: analyzing {sport_ability_summary(sport)}. Keep the full body visible, move with clean rhythm, and stop when speed or control drops."
    if mode == "Athletic Ability":
        return "Move naturally through the skill pattern while STIR reads footwork, posture, rhythm, and upper-body drive."
    if mode == "Locomotion Drill":
        return "Keep the torso tall, drive from the ground, and let the camera count clear movement cycles."
    if mode == "Athletic Power":
        return "Brace first, move explosively, and reset fully before the next effort."
    if mode == "Push-up":
        return "Brace your core, move chest and hips together, and finish each rep tall through the shoulders."
    if mode == "Squat":
        return "Set your feet, keep knees tracking over toes, and stand up with control."
    if mode == "Hinge":
        return "Push hips back first, keep the spine long, and finish tall without leaning back."
    if mode == "Shoulder Press":
        return "Keep ribs down, press smoothly, and avoid shrugging into the neck."
    if mode == "Chest Fly":
        return "Use a soft elbow, open under control, and squeeze without bouncing."
    if mode == "Static Hold":
        return "Stay steady, breathe slowly, and stop if grip, shoulder, or back pain appears."
    if mode == "Jumping Jack":
        return "Land softly, keep rhythm, and bring arms fully overhead before closing."
    return "Use a full controlled range and stop the set before form breaks."


def infer_camera_exercise(exercise_name: str) -> str:
    text = exercise_name.lower()
    if is_sport_exercise(exercise_name):
        return "Athletic Ability"
    if "jumping jack" in text:
        return "Jumping Jack"
    if "plank" in text or "dead hang" in text:
        return "Static Hold"
    if "pushup" in text or "push-up" in text:
        return "Push-up"
    if any(word in text for word in ["squat", "lunge", "leg press", "leg extension", "leg curl"]):
        return "Squat"
    if "calf" in text:
        return "Calf Raise"
    if "deadlift" in text or "back extension" in text:
        return "Hinge"
    if any(word in text for word in ["fly", "crossover", "pec deck"]):
        return "Chest Fly"
    if any(word in text for word in ["press", "raise", "shrug", "upright row", "face pull"]):
        return "Shoulder Press"
    if any(word in text for word in ["row", "pulldown", "pullup", "pullups", "curl", "pushdown"]):
        return "Bicep Curl"
    return "Bicep Curl"


def create_csv(logs: list[dict[str, Any]]) -> str:
    if not logs:
        return ""
    columns = [
        "timestamp",
        "customer",
        "day",
        "block",
        "exercise",
        "sets",
        "reps",
        "weight_kg",
        "duration_min",
        "rpe",
        "bmi",
        "readiness",
        "suggestion",
        "notes",
        "source",
        "session_id",
        "updated_at",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(logs)
    return buffer.getvalue()


def init_database() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL DEFAULT '',
                password_salt TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_login_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")
        user_columns = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        user_migrations = {
            "password_hash": "ALTER TABLE users ADD COLUMN password_hash TEXT NOT NULL DEFAULT ''",
            "password_salt": "ALTER TABLE users ADD COLUMN password_salt TEXT NOT NULL DEFAULT ''",
        }
        for column, statement in user_migrations.items():
            if column not in user_columns:
                conn.execute(statement)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workout_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 0,
                timestamp TEXT NOT NULL,
                customer TEXT NOT NULL,
                day TEXT NOT NULL,
                block TEXT NOT NULL,
                exercise TEXT NOT NULL,
                sets INTEGER NOT NULL,
                reps INTEGER NOT NULL,
                weight_kg REAL NOT NULL,
                duration_min INTEGER NOT NULL,
                rpe INTEGER NOT NULL,
                bmi REAL NOT NULL,
                readiness TEXT NOT NULL,
                suggestion TEXT NOT NULL,
                notes TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'Manual',
                session_id TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_workout_logs_exercise ON workout_logs(exercise)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_workout_logs_day ON workout_logs(day)")
        existing_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(workout_logs)").fetchall()
        }
        migrations = {
            "user_id": "ALTER TABLE workout_logs ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0",
            "source": "ALTER TABLE workout_logs ADD COLUMN source TEXT NOT NULL DEFAULT 'Manual'",
            "session_id": "ALTER TABLE workout_logs ADD COLUMN session_id TEXT NOT NULL DEFAULT ''",
            "updated_at": "ALTER TABLE workout_logs ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''",
        }
        for column, statement in migrations.items():
            if column not in existing_columns:
                conn.execute(statement)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sports_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 0,
                timestamp TEXT NOT NULL,
                customer TEXT NOT NULL,
                sport TEXT NOT NULL,
                drill TEXT NOT NULL,
                duration_min INTEGER NOT NULL,
                intensity INTEGER NOT NULL,
                suggestion TEXT NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sports_logs_sport ON sports_logs(sport)")
        sports_columns = {row[1] for row in conn.execute("PRAGMA table_info(sports_logs)").fetchall()}
        if "user_id" not in sports_columns:
            conn.execute("ALTER TABLE sports_logs ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mind_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 0,
                timestamp TEXT NOT NULL,
                customer TEXT NOT NULL,
                session_type TEXT NOT NULL,
                protocol TEXT NOT NULL,
                duration_min INTEGER NOT NULL,
                mood_before INTEGER NOT NULL,
                mood_after INTEGER NOT NULL,
                stress_before INTEGER NOT NULL,
                stress_after INTEGER NOT NULL,
                suggestion TEXT NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mind_logs_customer ON mind_logs(customer)")
        mind_columns = {row[1] for row in conn.execute("PRAGMA table_info(mind_logs)").fetchall()}
        if "user_id" not in mind_columns:
            conn.execute("ALTER TABLE mind_logs ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS habit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 0,
                entry_date TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                customer TEXT NOT NULL,
                habit TEXT NOT NULL,
                status TEXT NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_habit_logs_date ON habit_logs(entry_date)")
        habit_columns = {row[1] for row in conn.execute("PRAGMA table_info(habit_logs)").fetchall()}
        if "user_id" not in habit_columns:
            conn.execute("ALTER TABLE habit_logs ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")


def current_user_id() -> int:
    return int(st.session_state.get("user_id") or 0)


def fetch_logs(limit: int | None = None, user_id: int | None = None) -> list[dict[str, Any]]:
    init_database()
    resolved_user_id = current_user_id() if user_id is None else int(user_id)
    query = "SELECT * FROM workout_logs WHERE user_id = ? ORDER BY id DESC"
    params: tuple[Any, ...] = (resolved_user_id,)
    if limit is not None:
        query += " LIMIT ?"
        params = (resolved_user_id, limit)

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def fetch_table(table_name: str, limit: int | None = None, user_id: int | None = None) -> list[dict[str, Any]]:
    allowed = {"sports_logs", "mind_logs", "habit_logs"}
    if table_name not in allowed:
        raise ValueError("Unsupported table")

    init_database()
    resolved_user_id = current_user_id() if user_id is None else int(user_id)
    query = f"SELECT * FROM {table_name} WHERE user_id = ? ORDER BY id DESC"
    params: tuple[Any, ...] = (resolved_user_id,)
    if limit is not None:
        query += " LIMIT ?"
        params = (resolved_user_id, limit)

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def insert_log(row: dict[str, Any]) -> int:
    init_database()
    columns = [
        "user_id",
        "timestamp",
        "customer",
        "day",
        "block",
        "exercise",
        "sets",
        "reps",
        "weight_kg",
        "duration_min",
        "rpe",
        "bmi",
        "readiness",
        "suggestion",
        "notes",
        "source",
        "session_id",
        "updated_at",
    ]
    placeholders = ", ".join("?" for _ in columns)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            f"INSERT INTO workout_logs ({', '.join(columns)}) VALUES ({placeholders})",
            tuple(row[column] for column in columns),
        )
        return int(cursor.lastrowid)


def insert_sports_log(row: dict[str, Any]) -> int:
    init_database()
    columns = [
        "user_id",
        "timestamp",
        "customer",
        "sport",
        "drill",
        "duration_min",
        "intensity",
        "suggestion",
        "notes",
    ]
    placeholders = ", ".join("?" for _ in columns)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            f"INSERT INTO sports_logs ({', '.join(columns)}) VALUES ({placeholders})",
            tuple(row[column] for column in columns),
        )
        return int(cursor.lastrowid)


def insert_mind_log(row: dict[str, Any]) -> int:
    init_database()
    columns = [
        "user_id",
        "timestamp",
        "customer",
        "session_type",
        "protocol",
        "duration_min",
        "mood_before",
        "mood_after",
        "stress_before",
        "stress_after",
        "suggestion",
        "notes",
    ]
    placeholders = ", ".join("?" for _ in columns)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            f"INSERT INTO mind_logs ({', '.join(columns)}) VALUES ({placeholders})",
            tuple(row[column] for column in columns),
        )
        return int(cursor.lastrowid)


def insert_habit_log(row: dict[str, Any]) -> int:
    init_database()
    columns = ["user_id", "entry_date", "timestamp", "customer", "habit", "status", "notes"]
    placeholders = ", ".join("?" for _ in columns)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            f"INSERT INTO habit_logs ({', '.join(columns)}) VALUES ({placeholders})",
            tuple(row[column] for column in columns),
        )
        return int(cursor.lastrowid)


def update_camera_log(log_id: int, reps: int, duration_min: int, suggestion: str, notes: str) -> None:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE workout_logs
            SET reps = ?,
                duration_min = ?,
                suggestion = ?,
                notes = ?,
                updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (
                reps,
                duration_min,
                suggestion,
                notes,
                datetime.now().isoformat(timespec="seconds"),
                log_id,
                current_user_id(),
            ),
        )


def delete_all_logs() -> None:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        user_id = current_user_id()
        conn.execute("DELETE FROM workout_logs WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM sports_logs WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM mind_logs WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM habit_logs WHERE user_id = ?", (user_id,))


def database_summary(group_by: str) -> list[dict[str, Any]]:
    if group_by not in {"day", "exercise", "block", "customer"}:
        raise ValueError("Unsupported summary group")

    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT
                {group_by} AS name,
                COUNT(*) AS entries,
                SUM(sets) AS total_sets,
                SUM(reps) AS total_reps,
                ROUND(SUM(sets * reps * weight_kg), 1) AS volume_load,
                ROUND(AVG(rpe), 1) AS avg_rpe
            FROM workout_logs
            WHERE user_id = ?
            GROUP BY {group_by}
            ORDER BY total_reps DESC, entries DESC
            """,
            (current_user_id(),),
        ).fetchall()
    return [dict(row) for row in rows]


def sports_summary() -> list[dict[str, Any]]:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                sport,
                COUNT(*) AS sessions,
                SUM(duration_min) AS total_minutes,
                ROUND(AVG(intensity), 1) AS avg_intensity
            FROM sports_logs
            WHERE user_id = ?
            GROUP BY sport
            ORDER BY total_minutes DESC, sessions DESC
            """,
            (current_user_id(),),
        ).fetchall()
    return [dict(row) for row in rows]


def mind_summary() -> list[dict[str, Any]]:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                session_type,
                COUNT(*) AS sessions,
                SUM(duration_min) AS total_minutes,
                ROUND(AVG(mood_after - mood_before), 1) AS mood_change,
                ROUND(AVG(stress_before - stress_after), 1) AS stress_drop
            FROM mind_logs
            WHERE user_id = ?
            GROUP BY session_type
            ORDER BY sessions DESC, total_minutes DESC
            """,
            (current_user_id(),),
        ).fetchall()
    return [dict(row) for row in rows]


def habit_summary() -> list[dict[str, Any]]:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                habit,
                COUNT(*) AS entries,
                SUM(CASE WHEN status = 'Done' THEN 1 ELSE 0 END) AS done_count
            FROM habit_logs
            WHERE user_id = ?
            GROUP BY habit
            ORDER BY done_count DESC, entries DESC
            """,
            (current_user_id(),),
        ).fetchall()
    return [dict(row) for row in rows]


def completed_totals_for_day(day_key: str, customer: str) -> dict[str, dict[str, int]]:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT exercise, SUM(sets) AS sets_done, SUM(reps) AS reps_done
            FROM workout_logs
            WHERE day = ? AND customer = ? AND user_id = ?
            GROUP BY exercise
            """,
            (day_key, customer, current_user_id()),
        ).fetchall()

    totals: dict[str, dict[str, int]] = {}
    for row in rows:
        exercise = display_exercise_name(row["exercise"])
        current = totals.setdefault(exercise, {"sets_done": 0, "reps_done": 0})
        current["sets_done"] += int(row["sets_done"] or 0)
        current["reps_done"] += int(row["reps_done"] or 0)
    return totals


def program_table_rows(day_key: str, customer: str, target_sets: int) -> list[dict[str, Any]]:
    totals = completed_totals_for_day(day_key, customer)
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(plan_rows(day_key), start=1):
        exercise = row["Exercise"]
        done = totals.get(exercise, {"sets_done": 0, "reps_done": 0})
        sets_done = done["sets_done"]
        status = "Done" if sets_done >= target_sets else "Next" if sets_done == 0 else "In progress"
        rows.append(
            {
                "Order": index,
                "Block": row["Block"],
                "Exercise": exercise,
                "Target sets": target_sets,
                "Sets done": sets_done,
                "Reps done": done["reps_done"],
                "Status": status,
            }
            )
    return rows


def integrated_today_rows(day_key: str, sport: str, customer: str, target_sets: int) -> list[dict[str, Any]]:
    strength_rows = program_table_rows(day_key, customer, target_sets)
    totals = completed_totals_for_day(day_key, customer)
    rows: list[dict[str, Any]] = []
    for row in strength_rows:
        rows.append(
            {
                "Order": int(row["Order"]),
                "Track": "Strength",
                "Block": row["Block"],
                "Work": row["Exercise"],
                "Prescription": f"{row['Target sets']} sets",
                "Progress": f"{row['Sets done']} sets / {row['Reps done']} reps",
                "Status": row["Status"],
                "Coach cue": exercise_cue(row["Exercise"]),
            }
        )

    sport_plan = SPORT_PROGRAMS[sport]
    start_order = len(rows) + 1
    sport_total = totals.get(sport, {"sets_done": 0, "reps_done": 0})
    for offset, (drill, prescription, cue) in enumerate(sport_plan["drills"], start=0):
        reps_done = int(sport_total["reps_done"])
        sets_done = int(sport_total["sets_done"])
        rows.append(
            {
                "Order": start_order + offset,
                "Track": "Athletic",
                "Block": sport,
                "Work": drill,
                "Prescription": prescription,
                "Progress": f"{reps_done} ability counts" if reps_done and offset == 0 else "Included in single analyzer option",
                "Status": "Analyzed" if sets_done and offset == 0 else "Ability",
                "Coach cue": cue,
            }
        )
    return rows


def next_pending_exercise(day_key: str, customer: str, target_sets: int) -> str:
    for row in program_table_rows(day_key, customer, target_sets):
        if int(row["Sets done"]) < target_sets:
            return str(row["Exercise"])
    options = exercise_options_for_day(day_key)
    return options[0] if options else ""


def dataframe_from_rows(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=columns)


def parse_timestamp_date(value: Any) -> date:
    if not value:
        return datetime.now().date()
    try:
        return datetime.fromisoformat(str(value)).date()
    except ValueError:
        try:
            return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
        except ValueError:
            return datetime.now().date()


def current_week_bounds(today: date | None = None) -> tuple[date, date]:
    current = today or datetime.now().date()
    start = current - timedelta(days=current.weekday())
    return start, start + timedelta(days=6)


def filter_rows_this_week(rows: list[dict[str, Any]], date_key: str = "timestamp") -> list[dict[str, Any]]:
    start, end = current_week_bounds()
    return [row for row in rows if start <= parse_timestamp_date(row.get(date_key)) <= end]


def daily_progress_frame(
    workout_logs: list[dict[str, Any]],
    sports_logs: list[dict[str, Any]],
    mind_logs: list[dict[str, Any]],
    habit_logs: list[dict[str, Any]],
) -> pd.DataFrame:
    start, _ = current_week_bounds()
    rows: list[dict[str, Any]] = []
    for offset in range(7):
        day = start + timedelta(days=offset)
        day_iso = day.isoformat()
        workouts = [row for row in workout_logs if parse_timestamp_date(row.get("timestamp")) == day]
        sports = [row for row in sports_logs if parse_timestamp_date(row.get("timestamp")) == day]
        mind = [row for row in mind_logs if parse_timestamp_date(row.get("timestamp")) == day]
        habits = [row for row in habit_logs if str(row.get("entry_date", ""))[:10] == day_iso]
        sets = sum(int(row.get("sets") or 0) for row in workouts)
        reps = sum(int(row.get("reps") or 0) for row in workouts)
        sport_minutes = sum(int(row.get("duration_min") or 0) for row in sports)
        mind_minutes = sum(int(row.get("duration_min") or 0) for row in mind)
        habit_count = sum(1 for row in habits if row.get("status") == "Done")
        dedication = min(100, sets * 8 + min(reps, 120) * 0.25 + sport_minutes * 1.4 + mind_minutes * 1.2 + habit_count * 8)
        progress = min(100, sets * 10 + min(reps, 180) * 0.22 + sport_minutes * 0.9 + habit_count * 4)
        rows.append(
            {
                "date": day_iso,
                "day": day.strftime("%a"),
                "sets": sets,
                "reps": reps,
                "sport_minutes": sport_minutes,
                "mind_minutes": mind_minutes,
                "habits": habit_count,
                "dedication_score": round(dedication, 1),
                "progress_score": round(progress, 1),
            }
        )
    return pd.DataFrame(rows)


def weekly_learning_model(profile: dict[str, Any], guidance: dict[str, str]) -> dict[str, Any]:
    workout_logs = filter_rows_this_week(fetch_logs())
    sports_logs = filter_rows_this_week(fetch_table("sports_logs"))
    mind_logs = filter_rows_this_week(fetch_table("mind_logs"))
    habit_logs = filter_rows_this_week(fetch_table("habit_logs"), "entry_date")
    frame = daily_progress_frame(workout_logs, sports_logs, mind_logs, habit_logs)
    scores = frame["dedication_score"].to_numpy(dtype=float)
    days = np.arange(len(scores), dtype=float)
    if len(scores) >= 2 and float(np.std(scores)) > 0:
        slope, intercept = np.polyfit(days, scores, 1)
    else:
        slope, intercept = 0.0, float(scores[-1] if len(scores) else 0.0)
    next_week_prediction = [max(0, min(100, float(intercept + slope * day))) for day in range(7, 14)]
    avg_dedication = float(np.mean(scores)) if len(scores) else 0.0
    total_sets = int(frame["sets"].sum())
    total_reps = int(frame["reps"].sum())
    total_sport = int(frame["sport_minutes"].sum())
    total_mind = int(frame["mind_minutes"].sum())
    total_habits = int(frame["habits"].sum())

    suggestions: list[str] = []
    if total_sets < 6:
        suggestions.append("Next week, lock in at least 3 strength sessions with 2-3 clean working sets each.")
    if total_sport < 45:
        suggestions.append(f"Add two 20-minute {profile['primary_sport']} skill blocks before fatigue builds.")
    if total_mind < 25:
        suggestions.append("Use 5 minutes of breathwork or focus reset on at least 5 days.")
    if total_habits < 14:
        suggestions.append("Track two simple daily habits: hydration and sleep routine.")
    if slope < -3:
        suggestions.append("Your week is trending down. Reduce load slightly and protect consistency before intensity.")
    elif slope > 3:
        suggestions.append("Your dedication trend is rising. Progress one variable next week: reps, load, range, or speed.")
    if "Recover" in guidance["readiness"]:
        suggestions.append("Readiness is low. Make next week technique-led and prioritize sleep, mobility, and lower impact work.")
    if not suggestions:
        suggestions.append("Keep the same structure next week and add one small progression in your strongest area.")

    return {
        "frame": frame,
        "avg_dedication": round(avg_dedication, 1),
        "trend_slope": round(float(slope), 2),
        "next_week_target": round(float(np.mean(next_week_prediction)), 1),
        "total_sets": total_sets,
        "total_reps": total_reps,
        "total_sport": total_sport,
        "total_mind": total_mind,
        "total_habits": total_habits,
        "suggestions": suggestions,
    }


def coach_intro_text(profile: dict[str, Any], model: dict[str, Any]) -> str:
    return (
        f"Welcome {profile['customer_name']}. Start with Analyzer, choose Workout, "
        f"turn on the shared camera, complete your day's first exercise, then save skill or mind work. "
        f"This week's dedication average is {model['avg_dedication']}/100. "
        f"Next week's target is {model['next_week_target']}/100."
    )


def clean_web_text(value: Any, limit: int = 220) -> str:
    text_value = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text_value) <= limit:
        return text_value
    return text_value[: limit - 3].rstrip() + "..."


def coach_intent(message: str) -> str:
    text_value = message.lower()
    intent_map = {
        "start": ["start", "begin", "how to use", "guide", "steps"],
        "camera": ["camera", "webcam", "pose", "record", "count"],
        "recovery": ["recover", "recovery", "sore", "soreness", "pain", "injury", "sleep", "rest", "fatigue"],
        "mind": ["mind", "focus", "stress", "meditation", "breath", "drowsy", "study", "deep work", "anxiety"],
        "sport": ["sport", "drill", "speed", "agility", "skill", "athletic", "athlete"],
        "nutrition": ["food", "eat", "meal", "diet", "protein", "calorie", "nutrition", "weight", "bulk", "cut", "bmi", "muscle gain", "post workout", "post-workout", "whey"],
        "database": ["database", "data", "client", "log", "history", "stored", "progress"],
        "plan": ["next week", "improve", "suggest", "plan", "program", "routine", "schedule"],
    }
    for intent, keywords in intent_map.items():
        if any(keyword in text_value for keyword in keywords):
            return intent
    return "general"


def coach_search_query(message: str, profile: dict[str, Any], intent: str) -> str:
    topic = clean_web_text(message, 90)
    if intent == "recovery":
        topic = f"{topic} sports recovery sleep soreness evidence"
    elif intent == "mind":
        topic = f"{topic} focus meditation breathwork fatigue evidence"
    elif intent == "sport":
        topic = f"{topic} {profile['primary_sport']} drills athletic training evidence"
    elif intent == "nutrition":
        topic = f"{topic} {profile['goal']} protein training nutrition evidence"
    elif intent == "plan":
        topic = f"{topic} strength training progression weekly program evidence"
    else:
        topic = f"{topic} exercise sports performance evidence"
    return clean_web_text(topic, 190)


def topic_search_queries(message: str, profile: dict[str, Any], intent: str, depth: str = "Deep") -> list[str]:
    base = coach_search_query(message, profile, intent)
    queries = [base]
    if intent == "recovery":
        queries.extend(
            [
                f"{message} sleep soreness strength training recovery guidelines",
                f"{message} should I train heavy with low sleep soreness evidence",
            ]
        )
    elif intent == "mind":
        queries.extend(
            [
                f"{message} meditation breathwork focus stress evidence",
                f"{message} deep work drowsiness breathing posture research",
            ]
        )
    elif intent == "sport":
        queries.extend(
            [
                f"{profile['primary_sport']} drills improve performance {message}",
                f"{profile['primary_sport']} conditioning speed agility training evidence",
            ]
        )
    elif intent == "nutrition":
        queries.extend(
            [
                f"{message} protein resistance training nutrition position stand",
                f"{profile['goal']} calories protein strength training evidence",
            ]
        )
    elif intent == "camera":
        queries.extend(
            [
                f"{message} pose estimation workout form tracking",
                "MediaPipe pose landmarker exercise rep counting camera",
            ]
        )
    else:
        queries.extend(
            [
                f"{message} evidence based training solution",
                f"{message} sports performance research practical advice",
            ]
        )

    if depth == "Fast":
        queries = queries[:1]
    elif depth == "Balanced":
        queries = queries[:2]

    unique_queries: list[str] = []
    seen: set[str] = set()
    for query in queries:
        cleaned = clean_web_text(query, 190)
        lowered = cleaned.lower()
        if cleaned and lowered not in seen:
            unique_queries.append(cleaned)
            seen.add(lowered)
    return unique_queries


def strip_html_tags(markup: str) -> str:
    text_value = re.sub(r"(?is)<(script|style|noscript|svg).*?</\1>", " ", markup)
    text_value = re.sub(r"(?s)<[^>]+>", " ", text_value)
    text_value = html.unescape(text_value)
    return clean_web_text(text_value, 6000)


def decode_duckduckgo_url(raw_url: str) -> str:
    decoded = html.unescape(raw_url).strip()
    parsed = urlparse(decoded)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        uddg = parse_qs(parsed.query).get("uddg", [""])[0]
        if uddg:
            return unquote(uddg)
    return decoded


def source_domain(url: str) -> str:
    netloc = urlparse(url).netloc.lower().removeprefix("www.")
    return netloc or "source"


def keyword_terms(message: str, intent: str, profile: dict[str, Any]) -> set[str]:
    stop_words = {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "should",
        "what",
        "when",
        "how",
        "from",
        "have",
        "your",
        "you",
        "are",
        "can",
        "will",
        "today",
        "please",
        "best",
        "way",
        "after",
        "bad",
        "good",
        "does",
        "did",
        "like",
        "want",
        "need",
        "really",
        "tell",
        "give",
    }
    terms = {
        word
        for word in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", message.lower())
        if word not in stop_words
    }
    terms.update(re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", intent.lower()))
    terms.update(re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", profile.get("primary_sport", "").lower()))
    return terms


def extract_relevant_sentences(text_value: str, terms: set[str], limit: int = 420) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", clean_web_text(text_value, 3000))
    scored: list[tuple[int, str]] = []
    for sentence in sentences:
        lowered = sentence.lower()
        score = sum(1 for term in terms if term in lowered)
        if score:
            scored.append((score, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    chosen = " ".join(sentence for _, sentence in scored[:3]).strip()
    if not chosen:
        chosen = clean_web_text(text_value, limit)
    return clean_web_text(chosen, limit)


@st.cache_data(ttl=1800, show_spinner=False)
def duckduckgo_html_search(query: str, limit: int = 8) -> list[dict[str, str]]:
    try:
        response = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0 STIR research assistant"},
            timeout=12,
        )
        response.raise_for_status()
    except requests.RequestException:
        return []

    page = response.text
    link_pattern = re.compile(
        r'class="result__a" href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    snippet_pattern = re.compile(r'class="result__snippet"[^>]*>(?P<snippet>.*?)</a>', flags=re.IGNORECASE | re.DOTALL)
    snippets = [strip_html_tags(match.group("snippet")) for match in snippet_pattern.finditer(page)]
    results: list[dict[str, str]] = []
    for index, match in enumerate(link_pattern.finditer(page)):
        url = decode_duckduckgo_url(match.group("url"))
        title = clean_web_text(strip_html_tags(match.group("title")), 100)
        if not url.startswith(("http://", "https://")) or not title:
            continue
        snippet = snippets[index] if index < len(snippets) else source_domain(url)
        results.append({"title": title, "url": url, "snippet": clean_web_text(snippet, 260)})
        if len(results) >= limit:
            break
    return results


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_source_summary(url: str, message: str, intent: str, sport: str) -> str:
    if not url.startswith(("http://", "https://")):
        return ""
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 STIR research assistant"},
            timeout=10,
            allow_redirects=True,
        )
        response.raise_for_status()
    except requests.RequestException:
        return ""

    content_type = response.headers.get("content-type", "").lower()
    if "pdf" in content_type:
        return ""
    text_value = strip_html_tags(response.text)
    terms = keyword_terms(f"{message} {sport}", intent, {"primary_sport": sport})
    return extract_relevant_sentences(text_value, terms, 460)


def source_relevance_score(source: dict[str, str], message: str, intent: str, profile: dict[str, Any]) -> int:
    text_value = f"{source.get('title', '')} {source.get('snippet', '')} {source.get('url', '')}".lower()
    terms = keyword_terms(message, intent, profile)
    score = sum(1 for term in terms if term in text_value)
    intent_terms = {
        "recovery": {"sleep", "soreness", "sore", "recovery", "muscle", "training", "fatigue", "rest", "pain"},
        "mind": {"meditation", "focus", "stress", "breath", "breathing", "sleep", "fatigue", "mindfulness", "attention"},
        "sport": {"sport", "drill", "speed", "agility", "skill", "conditioning", profile.get("primary_sport", "").lower()},
        "nutrition": {"protein", "nutrition", "calorie", "diet", "creatine", "supplement", "muscle", "weight"},
        "camera": {"pose", "camera", "landmark", "tracking", "movement", "exercise", "mediapipe"},
        "plan": {"training", "strength", "program", "progression", "exercise", "sets", "reps"},
        "general": {"training", "exercise", "sport", "health", "performance"},
    }
    if any(term and term in text_value for term in intent_terms.get(intent, intent_terms["general"])):
        score += 3
    return score


def flatten_duckduckgo_topics(topics: list[dict[str, Any]]) -> list[dict[str, str]]:
    flattened: list[dict[str, str]] = []
    for topic in topics:
        if "Topics" in topic:
            flattened.extend(flatten_duckduckgo_topics(topic.get("Topics") or []))
            continue
        text_value = clean_web_text(topic.get("Text"), 220)
        url = str(topic.get("FirstURL") or "").strip()
        if text_value and url:
            title = text_value.split(" - ", 1)[0][:80]
            flattened.append({"title": title, "url": url, "snippet": text_value})
    return flattened


@st.cache_data(ttl=1800, show_spinner=False)
def duckduckgo_research(query: str) -> list[dict[str, str]]:
    try:
        response = requests.get(
            "https://api.duckduckgo.com/",
            params={
                "q": query,
                "format": "json",
                "no_html": "1",
                "skip_disambig": "1",
            },
            headers={"User-Agent": "STIR-local-coach/1.0"},
            timeout=8,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return []

    sources: list[dict[str, str]] = []
    abstract = clean_web_text(payload.get("AbstractText"), 260)
    abstract_url = str(payload.get("AbstractURL") or "").strip()
    heading = clean_web_text(payload.get("Heading"), 90) or "DuckDuckGo result"
    if abstract and abstract_url:
        sources.append({"title": heading, "url": abstract_url, "snippet": abstract})

    sources.extend(flatten_duckduckgo_topics(payload.get("RelatedTopics") or []))
    unique_sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for source in sources:
        if source["url"] not in seen_urls:
            unique_sources.append(source)
            seen_urls.add(source["url"])
        if len(unique_sources) >= 4:
            break
    return unique_sources


@st.cache_data(ttl=1800, show_spinner=False)
def wikipedia_research(query: str) -> list[dict[str, str]]:
    try:
        search_response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": query,
                "srlimit": 2,
            },
            headers={"User-Agent": "STIR-local-coach/1.0"},
            timeout=8,
        )
        search_response.raise_for_status()
        search_payload = search_response.json()
        candidates = search_payload.get("query", {}).get("search", [])
    except (requests.RequestException, ValueError):
        return []

    sources: list[dict[str, str]] = []
    for candidate in candidates:
        title = str(candidate.get("title") or "").strip()
        if not title:
            continue
        try:
            summary_response = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}",
                headers={"User-Agent": "STIR-local-coach/1.0"},
                timeout=8,
            )
            summary_response.raise_for_status()
            summary_payload = summary_response.json()
        except (requests.RequestException, ValueError):
            continue
        snippet = clean_web_text(summary_payload.get("extract"), 260)
        url = str(summary_payload.get("content_urls", {}).get("desktop", {}).get("page") or "").strip()
        if snippet and url:
            sources.append({"title": title, "url": url, "snippet": snippet})
    return sources


def internet_research(message: str, profile: dict[str, Any], intent: str, depth: str = "Deep") -> list[dict[str, str]]:
    queries = topic_search_queries(message, profile, intent, depth)
    source_key = intent if intent in TRUSTED_COACH_SOURCES else "plan"
    sources = list(TRUSTED_COACH_SOURCES.get(source_key, []))
    for query in queries:
        sources.extend(duckduckgo_html_search(query, limit=5 if depth == "Deep" else 3))
        sources.extend(duckduckgo_research(query))
    if len(sources) < 4:
        for query in queries[:2]:
            sources.extend(wikipedia_research(query))

    unique_sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for source in sources:
        url = source.get("url", "")
        if not url or url in seen_urls:
            continue
        enriched = dict(source)
        if source_relevance_score(enriched, message, intent, profile) <= 0:
            continue
        summary = fetch_source_summary(url, message, intent, profile.get("primary_sport", "")) if len(unique_sources) < 6 else ""
        if summary and "skip to content" not in summary.lower() and source_relevance_score({"title": enriched.get("title", ""), "snippet": summary, "url": url}, message, intent, profile) > 0:
            enriched["snippet"] = summary
        enriched["domain"] = source_domain(url)
        unique_sources.append(enriched)
        seen_urls.add(url)
        if len(unique_sources) >= (8 if depth == "Deep" else 5):
            break
    return unique_sources


def coerce_agent_answer(payload: Any) -> str:
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, list):
        parts = [coerce_agent_answer(item) for item in payload]
        return "\n\n".join(part for part in parts if part)
    if isinstance(payload, dict):
        for key in ("answer", "solution", "response", "reply", "content", "text", "output", "result"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        if "data" in payload:
            return coerce_agent_answer(payload["data"])
        if "json" in payload:
            return coerce_agent_answer(payload["json"])
    return ""


def call_agent_webhook(
    url: str,
    token: str,
    provider: str,
    message: str,
    profile: dict[str, Any],
    guidance: dict[str, str],
    model: dict[str, Any],
    snapshot: dict[str, Any],
    sources: list[dict[str, str]],
) -> tuple[str, str]:
    cleaned_url = url.strip()
    if not cleaned_url:
        return "", ""
    if not cleaned_url.startswith(("http://", "https://")):
        return "", f"{provider} URL must start with http:// or https://."

    payload = {
        "app": APP_NAME,
        "provider": provider,
        "question": message,
        "client_profile": {
            "name": profile["customer_name"],
            "goal": profile["goal"],
            "training_level": profile["experience"],
            "primary_sport": profile["primary_sport"],
            "mind_goal": profile["mind_goal"],
            "sleep_hours": profile["sleep_hours"],
            "soreness": profile["soreness"],
            "energy": profile["energy"],
            "injury_notes": profile["injury_notes"],
        },
        "guidance": guidance,
        "weekly_model": {
            "avg_dedication": model["avg_dedication"],
            "trend_slope": model["trend_slope"],
            "next_week_target": model["next_week_target"],
            "suggestions": model["suggestions"],
        },
        "local_database_snapshot": snapshot,
        "question_signals": parse_question_signals(message),
        "search_queries": topic_search_queries(message, profile, coach_intent(message), st.session_state.coach_search_depth),
        "research_sources": sources,
        "instruction": (
            "Act as STIR's R&Q coach. Search and reason deeply about the user's exact question, "
            "use the client profile and local database snapshot, cite sources when possible, and return a concise personalized solution."
        ),
    }
    headers = {"Content-Type": "application/json"}
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"

    try:
        response = requests.post(cleaned_url, json=payload, headers=headers, timeout=45)
        response.raise_for_status()
    except requests.RequestException as exc:
        return "", f"{provider} agent request failed: {exc}"

    content_type = response.headers.get("content-type", "").lower()
    if "json" in content_type:
        try:
            answer = coerce_agent_answer(response.json())
        except ValueError:
            answer = response.text.strip()
    else:
        answer = response.text.strip()
    return clean_web_text(answer, 5000), ""


def external_agent_reply(
    message: str,
    profile: dict[str, Any],
    guidance: dict[str, str],
    model: dict[str, Any],
    snapshot: dict[str, Any],
    sources: list[dict[str, str]],
) -> tuple[str, list[str]]:
    if not st.session_state.get("coach_use_agent_webhooks", False):
        return "", []

    errors: list[str] = []
    endpoints = [
        ("n8n", st.session_state.get("coach_n8n_webhook_url", "")),
        ("Airia", st.session_state.get("coach_airia_webhook_url", "")),
    ]
    for provider, url in endpoints:
        answer, error = call_agent_webhook(
            url=url,
            token=st.session_state.get("coach_agent_token", ""),
            provider=provider,
            message=message,
            profile=profile,
            guidance=guidance,
            model=model,
            snapshot=snapshot,
            sources=sources,
        )
        if answer:
            return answer, errors
        if error:
            errors.append(error)
    return "", errors


def recent_training_snapshot(profile: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    logs = filter_rows_this_week(fetch_logs())
    sports_logs = filter_rows_this_week(fetch_table("sports_logs"))
    mind_logs = filter_rows_this_week(fetch_table("mind_logs"))
    habit_logs = filter_rows_this_week(fetch_table("habit_logs"), "entry_date")
    top_exercise = "No logged exercise yet"
    if logs:
        exercise_counts: dict[str, int] = {}
        for row in logs:
            exercise_counts[row["exercise"]] = exercise_counts.get(row["exercise"], 0) + int(row["reps"] or 0)
        top_exercise = max(exercise_counts, key=exercise_counts.get)

    avg_rpe = 0.0
    if logs:
        avg_rpe = round(sum(int(row["rpe"] or 0) for row in logs) / len(logs), 1)

    next_exercise = next_pending_exercise(profile["active_day"], profile["customer_name"], int(profile["target_sets"]))
    return {
        "workout_entries": len(logs),
        "sport_entries": len(sports_logs),
        "mind_entries": len(mind_logs),
        "habit_entries": len(habit_logs),
        "top_exercise": top_exercise,
        "avg_rpe": avg_rpe,
        "next_exercise": next_exercise,
        "weekly_sets": model["total_sets"],
        "weekly_reps": model["total_reps"],
        "weekly_sport": model["total_sport"],
        "weekly_mind": model["total_mind"],
    }


def parse_question_signals(message: str) -> dict[str, Any]:
    text_value = message.lower()
    signals: dict[str, Any] = {}

    sleep_match = re.search(r"(?:slept|sleep|sleeping)\D{0,12}(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)", text_value)
    if not sleep_match:
        sleep_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\D{0,12}(?:sleep|slept)", text_value)
    if sleep_match:
        signals["reported_sleep"] = float(sleep_match.group(1))

    soreness_match = re.search(r"(?:soreness|sore)\D{0,12}(\d{1,2})(?:\s*/\s*10)?", text_value)
    if soreness_match:
        signals["reported_soreness"] = max(0, min(10, int(soreness_match.group(1))))
    elif any(word in text_value for word in ["sore", "soreness", "aching", "stiff"]):
        signals["soreness_mentioned"] = True

    energy_match = re.search(r"(?:energy)\D{0,12}(\d{1,2})(?:\s*/\s*10)?", text_value)
    if energy_match:
        signals["reported_energy"] = max(0, min(10, int(energy_match.group(1))))

    if any(word in text_value for word in ["heavy", "max", "pr", "one rep max", "1rm"]):
        signals["heavy_intent"] = True
    if any(word in text_value for word in ["pain", "injury", "injured", "sharp"]):
        signals["pain_or_injury"] = True
    return signals


def format_question_signals(signals: dict[str, Any]) -> str:
    parts: list[str] = []
    if "reported_sleep" in signals:
        parts.append(f"reported sleep {signals['reported_sleep']:.1f}h")
    if "reported_soreness" in signals:
        parts.append(f"reported soreness {signals['reported_soreness']}/10")
    elif signals.get("soreness_mentioned"):
        parts.append("soreness mentioned")
    if "reported_energy" in signals:
        parts.append(f"reported energy {signals['reported_energy']}/10")
    if signals.get("heavy_intent"):
        parts.append("heavy training asked")
    if signals.get("pain_or_injury"):
        parts.append("pain or injury mentioned")
    return ", ".join(parts)


def personalized_action_plan(
    intent: str,
    message: str,
    profile: dict[str, Any],
    guidance: dict[str, str],
    model: dict[str, Any],
    snapshot: dict[str, Any],
) -> list[str]:
    action_items: list[str] = []
    readiness = guidance["readiness"]
    question_signals = parse_question_signals(message)
    if intent == "start":
        action_items = [
            "Open Analyzer, keep the mode on Workout, and finish the next pending exercise first.",
            f"Today's first tracked move should be {snapshot['next_exercise']} with {profile['target_sets']} working sets.",
            "After the set, let the camera save reps automatically or press Save camera reps now from Log.",
        ]
    elif intent == "camera":
        action_items = [
            "Use the shared camera controls once; the same feed supports workout reps, athletic analyzers, and mind-state tracking.",
            "Keep full body visible for reps and upper chest/face visible for focus, breathwork, or fatigue checks.",
            "If reps are missed, lower detection confidence slightly and improve lighting before changing exercises.",
        ]
    elif intent == "recovery":
        if question_signals.get("reported_sleep", profile["sleep_hours"]) < 6 or question_signals.get("soreness_mentioned"):
            first_step = "Do not train heavy first. Run a warmup check, keep the first working set at RPE 6-7, and only progress if movement feels smooth."
        elif question_signals.get("heavy_intent"):
            first_step = "Heavy work is allowed only if warmup speed, joint comfort, and technique all look normal on camera."
        else:
            first_step = f"Your readiness is {readiness}. Today should follow this rule: {guidance['recovery']}"
        action_items = [
            first_step,
            "If pain is sharp, joint-based, or changes your movement, stop the lift and treat it as an injury decision, not a motivation decision.",
            "Use 5-8 minutes of easy mobility plus slow nasal breathing before deciding whether to train heavy.",
        ]
    elif intent == "mind":
        action_items = [
            f"Your mind goal is {profile['mind_goal']}. Use Mental for behavior signals only, not true brain-state measurement.",
            f"Do {recommended_mind_session(profile)[0]} with {recommended_mind_session(profile)[1]} for 5 minutes, then log mood and stress.",
            "If focus drops, use a 25-minute deep-work block, phone away from the desk, and one posture reset halfway through.",
        ]
    elif intent == "sport":
        sport_plan = SPORT_PROGRAMS[profile["primary_sport"]]
        first_drill = sport_plan["drills"][0][0]
        action_items = [
            f"For {profile['primary_sport']}, start with {first_drill}; keep it sharp before fatigue builds.",
            f"Logged skill time this week is {snapshot['weekly_sport']} minutes. Add two 20-minute skill blocks if you are under 45 minutes.",
            "Use the camera as a posture and movement-quality monitor, then save drill duration and intensity.",
        ]
    elif intent == "nutrition":
        action_items = [
            f"Your goal is {profile['goal']} and BMI is body-context only, not a complete health diagnosis.",
            "For muscle gain, progress training first and keep protein consistent; for fat loss, protect strength and use a moderate calorie deficit.",
            "Track weight trend, sleep, training performance, and hunger together instead of changing diet from one measurement.",
        ]
    elif intent == "database":
        action_items = [
            "Your account data is separated by sign-in, and Database shows workout, skill, mind, and habit tables for the current user.",
            f"This week has {snapshot['workout_entries']} workout rows, {snapshot['sport_entries']} skill rows, and {snapshot['mind_entries']} mind rows.",
            "Camera-counted reps are stored as Analyzer entries once the set crosses the auto-save threshold.",
        ]
    elif intent == "plan":
        action_items = model["suggestions"][:3]
    else:
        action_items = [
            f"Next best action: complete {snapshot['next_exercise']} and keep RPE around 7 unless readiness is high.",
            f"Your weekly data: {snapshot['weekly_sets']} sets, {snapshot['weekly_reps']} reps, {snapshot['weekly_sport']} skill minutes, {snapshot['weekly_mind']} mind minutes.",
            "Ask a specific question about recovery, sport, nutrition, focus, camera, or next week for a sharper answer.",
        ]
    return action_items


def research_findings(sources: list[dict[str, str]], limit: int = 4) -> list[str]:
    findings: list[str] = []
    for source in sources[:limit]:
        title = clean_web_text(source.get("title", "Source"), 80)
        snippet = clean_web_text(source.get("snippet", ""), 260)
        domain = source.get("domain") or source_domain(source.get("url", ""))
        if snippet:
            findings.append(f"{title} ({domain}): {snippet}")
    return findings


def search_based_solution(message: str, intent: str, sources: list[dict[str, str]]) -> str:
    combined = " ".join(source.get("snippet", "") for source in sources).lower()
    text_value = message.lower()
    if any(word in text_value for word in ["creatine", "supplement"]):
        return "Treat supplementation as secondary: first fix sleep, calories, protein, hydration, and consistent training. Use supplements only if they match your health status and product quality is reliable."
    if any(word in text_value for word in ["pain", "injury", "sharp", "swelling"]):
        return "The solution is not to push through. Stop the painful pattern, choose pain-free range, and get a qualified assessment if pain is sharp, swelling appears, or symptoms repeat."
    if any(word in text_value for word in ["sleep", "slept", "tired", "fatigue"]) or "sleep" in combined:
        return "Make today's plan recovery-biased: extend warmup, keep top sets submaximal, and use the session to preserve technique rather than prove strength."
    if any(word in text_value for word in ["sore", "soreness", "doms"]) or "soreness" in combined:
        return "Use movement quality as the gate. If soreness improves during warmup, train moderate; if it worsens or changes your mechanics, switch to mobility, light pump work, or skill practice."
    if intent == "nutrition":
        return "Match nutrition to the goal and the training signal: protein consistency, stable hydration, and measured calorie changes beat random day-to-day diet changes."
    if intent == "mind":
        return "Use the smallest repeatable mind protocol: one timed block, one breath protocol, one visible-behavior metric, then log the before/after score."
    if intent == "sport":
        return "Train skill quality before fatigue, then conditioning. Keep drill quality measurable through time, intensity, and notes."
    return "Use the search findings as constraints, then choose one measurable action: reps, load, duration, sleep target, focus block, or recovery protocol."


def ai_coach_reply(
    message: str,
    profile: dict[str, Any],
    guidance: dict[str, str],
    model: dict[str, Any],
    use_internet: bool = True,
    search_depth: str = "Deep",
) -> str:
    intent = coach_intent(message)
    snapshot = recent_training_snapshot(profile, model)
    question_signals = parse_question_signals(message)
    sources = internet_research(message, profile, intent, search_depth) if use_internet else []
    agent_answer, agent_errors = external_agent_reply(message, profile, guidance, model, snapshot, sources)
    if agent_answer:
        source_lines = "\n".join(
            f"- [{source['title']}]({source['url']}) - {source['snippet']}" for source in sources[:6]
        )
        return (
            f"**R&Q answer for {profile['customer_name']}**\n\n"
            f"{agent_answer}\n\n"
            f"**Local context used:** readiness `{guidance['readiness']}`, sleep `{profile['sleep_hours']:.1f}h`, "
            f"soreness `{profile['soreness']}/10`, energy `{profile['energy']}/10`, weekly work "
            f"`{snapshot['weekly_sets']} sets / {snapshot['weekly_reps']} reps`.\n\n"
            f"**Search sources passed to the agent:**\n{source_lines if source_lines else 'No live sources were available.'}"
        )
    response_parts = [
        f"**Personalized answer for {profile['customer_name']}**",
        (
            f"Your current data: readiness `{guidance['readiness']}`, sleep `{profile['sleep_hours']:.1f}h`, "
            f"soreness `{profile['soreness']}/10`, energy `{profile['energy']}/10`, "
            f"weekly work `{snapshot['weekly_sets']} sets / {snapshot['weekly_reps']} reps`, "
            f"skill `{snapshot['weekly_sport']} min`, mind `{snapshot['weekly_mind']} min`."
        ),
    ]
    signal_summary = format_question_signals(question_signals)
    if signal_summary:
        response_parts.append(f"Your question adds: `{signal_summary}`.")

    if profile["injury_notes"].strip():
        response_parts.append(f"**Limitation note:** you entered `{profile['injury_notes'].strip()}`. Keep the plan pain-free and conservative.")

    if sources:
        response_parts.append(f"**Internet evidence used ({len(sources)} sources searched):**")
        for source in sources:
            response_parts.append(f"- [{source['title']}]({source['url']}) - {source['snippet']}")
    elif use_internet:
        response_parts.append(
            "**Internet evidence used:** live search did not return a reliable source right now, so I used your local database and profile only."
        )
    else:
        response_parts.append("**Internet evidence used:** off for this reply.")
    if agent_errors:
        response_parts.append("**Automation agent status:** " + " ".join(agent_errors))

    response_parts.append("This is training guidance, not a medical diagnosis.")
    return "\n\n".join(response_parts)


def speak_button(text_to_speak: str, button_label: str = "Play voice guide") -> None:
    payload = json.dumps(text_to_speak)
    components.html(
        f"""
        <button id="speak-btn" style="width:100%;min-height:42px;border-radius:8px;border:1px solid #999;background:#111;color:#fff;font-weight:700;cursor:pointer;">
          {button_label}
        </button>
        <script>
        const button = document.getElementById("speak-btn");
        button.onclick = () => {{
          const utterance = new SpeechSynthesisUtterance({payload});
          utterance.rate = 0.95;
          utterance.pitch = 1.0;
          window.speechSynthesis.cancel();
          window.speechSynthesis.speak(utterance);
        }};
        </script>
        """,
        height=58,
    )


def auto_speak(text_to_speak: str, reply_id: int) -> None:
    payload = json.dumps(text_to_speak)
    components.html(
        f"""
        <script>
        const replyId = {int(reply_id)};
        const key = "stir-spoken-" + replyId;
        if (!window.sessionStorage.getItem(key)) {{
          const utterance = new SpeechSynthesisUtterance({payload});
          utterance.rate = 0.95;
          utterance.pitch = 1.0;
          window.speechSynthesis.cancel();
          window.speechSynthesis.speak(utterance);
          window.sessionStorage.setItem(key, "1");
        }}
        </script>
        """,
        height=0,
    )


def transcribe_audio_question(audio_file: Any) -> tuple[str, str]:
    if audio_file is None:
        return "", "Record a question first."
    if sr is None:
        return "", f"Voice transcription needs SpeechRecognition installed. Current error: {SPEECH_IMPORT_ERROR}"

    try:
        audio_bytes = audio_file.getvalue()
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        transcript = recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return "", "I could not understand the recording. Try again closer to the microphone."
    except sr.RequestError as exc:
        return "", f"Speech recognition internet request failed: {exc}"
    except Exception as exc:
        return "", f"Could not transcribe this recording: {exc}"

    return transcript.strip(), ""


def ensure_pose_model() -> tuple[bool, str]:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return True, str(MODEL_PATH)

    for url in MODEL_URLS:
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            MODEL_PATH.write_bytes(response.content)
            if MODEL_PATH.stat().st_size > 1_000_000:
                return True, str(MODEL_PATH)
        except requests.RequestException:
            continue

    return False, "Could not download pose_landmarker_lite.task. Check internet access and try again."


@st.cache_resource(show_spinner=False)
def load_pose_landmarker(
    model_path: str,
    detection_confidence: float,
    presence_confidence: float,
    tracking_confidence: float,
):
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=detection_confidence,
        min_pose_presence_confidence=presence_confidence,
        min_tracking_confidence=tracking_confidence,
    )
    return vision.PoseLandmarker.create_from_options(options)


def landmark_xy(landmarks: list[Any], index: int) -> np.ndarray:
    point = landmarks[index]
    return np.array([point.x, point.y], dtype=np.float32)


def landmark_score(landmark: Any) -> float:
    visibility = getattr(landmark, "visibility", 1.0)
    presence = getattr(landmark, "presence", 1.0)
    return float(min(visibility if visibility is not None else 1.0, presence if presence is not None else 1.0))


def choose_side(landmarks: list[Any], joint_names: tuple[str, str, str]) -> str:
    left_indices = [LANDMARK_NAMES[f"left_{name}"] for name in joint_names]
    right_indices = [LANDMARK_NAMES[f"right_{name}"] for name in joint_names]
    left_score = sum(landmark_score(landmarks[index]) for index in left_indices)
    right_score = sum(landmark_score(landmarks[index]) for index in right_indices)
    return "left" if left_score >= right_score else "right"


def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angle = abs(math.degrees(radians))
    return 360 - angle if angle > 180 else angle


def joint_angle(landmarks: list[Any], side: str, a: str, b: str, c: str) -> float:
    a_point = landmark_xy(landmarks, LANDMARK_NAMES[f"{side}_{a}"])
    b_point = landmark_xy(landmarks, LANDMARK_NAMES[f"{side}_{b}"])
    c_point = landmark_xy(landmarks, LANDMARK_NAMES[f"{side}_{c}"])
    return calculate_angle(a_point, b_point, c_point)


def process_bicep_curl(landmarks: list[Any]) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("shoulder", "elbow", "wrist"))
    angle = joint_angle(landmarks, side, "shoulder", "elbow", "wrist")
    reps = st.session_state.reps
    stage = st.session_state.stage

    if angle > 160:
        stage = "Down"
        feedback = "Arm extended. Curl without swinging the shoulder."
    elif angle < 40 and stage == "Down":
        reps += 1
        stage = "Up"
        feedback = "Rep counted. Control the lowering phase."
    elif angle < 40:
        stage = "Up"
        feedback = "Top position. Keep elbow close to the body."
    else:
        feedback = "Move through the full elbow range."
    return reps, stage, angle, feedback


def process_squat(landmarks: list[Any]) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("hip", "knee", "ankle"))
    angle = joint_angle(landmarks, side, "hip", "knee", "ankle")
    reps = st.session_state.reps
    stage = st.session_state.stage

    if angle < 90:
        stage = "Down"
        feedback = "Depth reached. Keep knees tracking over toes."
    elif angle > 160 and stage == "Down":
        reps += 1
        stage = "Standing"
        feedback = "Rep counted. Stand tall without locking aggressively."
    elif angle > 160:
        stage = "Standing"
        feedback = "Standing. Brace before the next descent."
    else:
        feedback = "Control the descent and keep your chest lifted."
    return reps, stage, angle, feedback


def process_pushup(landmarks: list[Any]) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("shoulder", "elbow", "wrist"))
    angle = joint_angle(landmarks, side, "shoulder", "elbow", "wrist")
    reps = st.session_state.reps
    stage = st.session_state.stage

    if angle < 90:
        stage = "Down"
        feedback = "Bottom reached. Keep body in one line."
    elif angle > 150 and stage == "Down":
        reps += 1
        stage = "Up"
        feedback = "Rep counted. Lock the core before lowering again."
    elif angle > 150:
        stage = "Up"
        feedback = "Top position. Keep shoulders stacked over wrists."
    else:
        feedback = "Lower with control and avoid dropping the hips."
    return reps, stage, angle, feedback


def process_jumping_jack(landmarks: list[Any]) -> tuple[int, str, float, str]:
    left_wrist = landmark_xy(landmarks, LANDMARK_NAMES["left_wrist"])
    right_wrist = landmark_xy(landmarks, LANDMARK_NAMES["right_wrist"])
    left_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["left_shoulder"])
    right_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["right_shoulder"])
    left_hip = landmark_xy(landmarks, LANDMARK_NAMES["left_hip"])
    right_hip = landmark_xy(landmarks, LANDMARK_NAMES["right_hip"])
    left_ankle = landmark_xy(landmarks, LANDMARK_NAMES["left_ankle"])
    right_ankle = landmark_xy(landmarks, LANDMARK_NAMES["right_ankle"])

    wrist_height = (left_wrist[1] + right_wrist[1]) / 2
    shoulder_height = (left_shoulder[1] + right_shoulder[1]) / 2
    hip_height = (left_hip[1] + right_hip[1]) / 2
    ankle_distance = abs(left_ankle[0] - right_ankle[0])
    wrist_distance = abs(left_wrist[0] - right_wrist[0])
    spread_score = (ankle_distance + wrist_distance) * 100

    reps = st.session_state.reps
    stage = st.session_state.stage
    is_open = wrist_height < shoulder_height and ankle_distance > 0.22
    is_closed = wrist_height > hip_height - 0.05 and ankle_distance < 0.17

    if is_open:
        stage = "Open"
        feedback = "Open position. Land softly and keep rhythm."
    elif is_closed and stage == "Open":
        reps += 1
        stage = "Closed"
        feedback = "Rep counted. Stay light through the feet."
    elif is_closed:
        stage = "Closed"
        feedback = "Closed position. Drive arms overhead for the next rep."
    else:
        feedback = "Open arms above shoulders and step or jump legs apart."

    return reps, stage, spread_score, feedback


def process_upper_body_rep(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("shoulder", "elbow", "wrist"))
    angle = joint_angle(landmarks, side, "shoulder", "elbow", "wrist")
    reps = st.session_state.reps
    stage = st.session_state.stage

    if angle > 155:
        stage = "Extended"
        feedback = f"{exercise_name}: extended position. Keep shoulders steady and control the load."
    elif angle < 75 and stage == "Extended":
        reps += 1
        stage = "Contracted"
        feedback = f"{exercise_name}: rep counted. Keep the next rep smooth."
    elif angle < 75:
        stage = "Contracted"
        feedback = f"{exercise_name}: contracted position. Avoid rushing the return."
    else:
        feedback = f"{exercise_name}: move through a controlled elbow path."
    return reps, stage, angle, feedback


def process_lower_body_rep(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("hip", "knee", "ankle"))
    angle = joint_angle(landmarks, side, "hip", "knee", "ankle")
    reps = st.session_state.reps
    stage = st.session_state.stage

    if angle < 105:
        stage = "Bottom"
        feedback = f"{exercise_name}: bottom range reached. Keep control through the knee and hip."
    elif angle > 158 and stage == "Bottom":
        reps += 1
        stage = "Top"
        feedback = f"{exercise_name}: rep counted. Reset posture before the next rep."
    elif angle > 158:
        stage = "Top"
        feedback = f"{exercise_name}: top position. Brace before descending."
    else:
        feedback = f"{exercise_name}: use a steady tempo and keep alignment clean."
    return reps, stage, angle, feedback


def process_hinge(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("shoulder", "hip", "knee"))
    angle = joint_angle(landmarks, side, "shoulder", "hip", "knee")
    reps = st.session_state.reps
    stage = st.session_state.stage

    if angle < 115:
        stage = "Hinged"
        feedback = f"{exercise_name}: hinge position. Keep the spine long and brace."
    elif angle > 165 and stage == "Hinged":
        reps += 1
        stage = "Tall"
        feedback = f"{exercise_name}: rep counted. Finish tall without leaning back."
    elif angle > 165:
        stage = "Tall"
        feedback = f"{exercise_name}: tall position. Push hips back to start the next rep."
    else:
        feedback = f"{exercise_name}: hinge from the hips, not the lower back."
    return reps, stage, angle, feedback


def process_raise_or_press(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("hip", "shoulder", "wrist"))
    angle = joint_angle(landmarks, side, "hip", "shoulder", "wrist")
    reps = st.session_state.reps
    stage = st.session_state.stage

    if angle < 35:
        stage = "Lowered"
        feedback = f"{exercise_name}: lowered position. Set the shoulder before lifting."
    elif angle > 85 and stage == "Lowered":
        reps += 1
        stage = "Raised"
        feedback = f"{exercise_name}: rep counted. Keep ribs down and neck relaxed."
    elif angle > 85:
        stage = "Raised"
        feedback = f"{exercise_name}: top position. Control the descent."
    else:
        feedback = f"{exercise_name}: lift through the shoulder without swinging."
    return reps, stage, angle, feedback


def process_static_hold(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    side = choose_side(landmarks, ("shoulder", "hip", "ankle"))
    angle = joint_angle(landmarks, side, "shoulder", "hip", "ankle")
    st.session_state.stage = "Holding"
    feedback = f"{exercise_name}: hold steady. Keep breathing and stop if grip, shoulder, or back pain appears."
    return st.session_state.reps, "Holding", angle, feedback


def process_locomotion_drill(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    left_ankle = landmark_xy(landmarks, LANDMARK_NAMES["left_ankle"])
    right_ankle = landmark_xy(landmarks, LANDMARK_NAMES["right_ankle"])
    left_knee = landmark_xy(landmarks, LANDMARK_NAMES["left_knee"])
    right_knee = landmark_xy(landmarks, LANDMARK_NAMES["right_knee"])
    ankle_spread = abs(left_ankle[0] - right_ankle[0])
    knee_lift_delta = abs(left_knee[1] - right_knee[1])
    movement_score = (ankle_spread * 70) + (knee_lift_delta * 120)

    reps = st.session_state.reps
    stage = st.session_state.stage
    drive_phase = ankle_spread > 0.18 or knee_lift_delta > 0.055
    reset_phase = ankle_spread < 0.12 and knee_lift_delta < 0.035

    if drive_phase:
        stage = "Drive"
        feedback = f"{exercise_name}: drive phase. Stay tall and move with sharp ground contact."
    elif reset_phase and stage == "Drive":
        reps += 1
        stage = "Reset"
        feedback = f"{exercise_name}: effort counted. Reset cleanly before the next burst."
    elif reset_phase:
        stage = "Reset"
        feedback = f"{exercise_name}: ready position. Start the next sharp movement."
    else:
        feedback = f"{exercise_name}: keep the full body visible and make each movement clear."

    return reps, stage, movement_score, feedback


def process_athletic_power(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    left_wrist = landmark_xy(landmarks, LANDMARK_NAMES["left_wrist"])
    right_wrist = landmark_xy(landmarks, LANDMARK_NAMES["right_wrist"])
    left_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["left_shoulder"])
    right_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["right_shoulder"])
    left_reach = float(np.linalg.norm(np.array(left_wrist) - np.array(left_shoulder)))
    right_reach = float(np.linalg.norm(np.array(right_wrist) - np.array(right_shoulder)))
    reach_score = max(left_reach, right_reach) * 100

    reps = st.session_state.reps
    stage = st.session_state.stage
    extended = reach_score > 38
    reset = reach_score < 25

    if extended:
        stage = "Explode"
        feedback = f"{exercise_name}: power phase. Brace, extend, and stay balanced."
    elif reset and stage == "Explode":
        reps += 1
        stage = "Reset"
        feedback = f"{exercise_name}: effort counted. Reset posture before the next rep."
    elif reset:
        stage = "Reset"
        feedback = f"{exercise_name}: reset position. Build power without rushing."
    else:
        feedback = f"{exercise_name}: make the intent clear while keeping posture controlled."

    return reps, stage, reach_score, feedback


def process_sport_ability(landmarks: list[Any], exercise_name: str) -> tuple[int, str, float, str]:
    sport = sport_for_exercise(exercise_name)
    left_ankle = landmark_xy(landmarks, LANDMARK_NAMES["left_ankle"])
    right_ankle = landmark_xy(landmarks, LANDMARK_NAMES["right_ankle"])
    left_knee = landmark_xy(landmarks, LANDMARK_NAMES["left_knee"])
    right_knee = landmark_xy(landmarks, LANDMARK_NAMES["right_knee"])
    left_wrist = landmark_xy(landmarks, LANDMARK_NAMES["left_wrist"])
    right_wrist = landmark_xy(landmarks, LANDMARK_NAMES["right_wrist"])
    left_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["left_shoulder"])
    right_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["right_shoulder"])
    side = choose_side(landmarks, ("shoulder", "hip", "knee"))

    ankle_spread = abs(left_ankle[0] - right_ankle[0])
    knee_drive = abs(left_knee[1] - right_knee[1])
    left_reach = float(np.linalg.norm(np.array(left_wrist) - np.array(left_shoulder)))
    right_reach = float(np.linalg.norm(np.array(right_wrist) - np.array(right_shoulder)))
    reach_score = max(left_reach, right_reach)
    posture_angle = joint_angle(landmarks, side, "shoulder", "hip", "knee")
    posture_quality = max(0.0, 1.0 - abs(posture_angle - 170.0) / 80.0)
    ability_score = (ankle_spread * 85) + (knee_drive * 120) + (reach_score * 65) + (posture_quality * 25)

    reps = st.session_state.reps
    stage = st.session_state.stage
    active_phase = ability_score > 62
    reset_phase = ability_score < 42

    if active_phase:
        stage = "Ability phase"
        feedback = f"{sport}: analyzing footwork, posture, rhythm, and power. Keep movement sharp and controlled."
    elif reset_phase and stage == "Ability phase":
        reps += 1
        stage = "Reset"
        feedback = f"{sport}: ability cycle counted. Reset cleanly before the next effort."
    elif reset_phase:
        stage = "Reset"
        feedback = f"{sport}: ready position. Start the next clear skill movement."
    else:
        feedback = f"{sport}: stay fully visible so STIR can read lower-body drive and upper-body control together."

    return reps, stage, ability_score, feedback


def evaluate_exercise(exercise: str, landmarks: list[Any]) -> tuple[int, str, float, str]:
    mode = infer_camera_exercise(exercise)
    if mode == "Bicep Curl":
        return process_bicep_curl(landmarks)
    if mode == "Squat":
        return process_lower_body_rep(landmarks, exercise)
    if mode == "Push-up":
        return process_pushup(landmarks)
    if mode == "Jumping Jack":
        return process_jumping_jack(landmarks)
    if mode == "Hinge":
        return process_hinge(landmarks, exercise)
    if mode in {"Shoulder Press", "Chest Fly"}:
        return process_raise_or_press(landmarks, exercise)
    if mode == "Static Hold":
        return process_static_hold(landmarks, exercise)
    if mode == "Locomotion Drill":
        return process_locomotion_drill(landmarks, exercise)
    if mode == "Athletic Power":
        return process_athletic_power(landmarks, exercise)
    if mode == "Athletic Ability":
        return process_sport_ability(landmarks, exercise)
    if mode == "Calf Raise":
        return process_lower_body_rep(landmarks, exercise)
    return process_upper_body_rep(landmarks, exercise)


def clamp_score(value: float) -> int:
    return int(max(0, min(100, round(value))))


def tracked_mind_points(landmarks: list[Any]) -> np.ndarray:
    indices = [
        LANDMARK_NAMES["nose"],
        LANDMARK_NAMES["left_shoulder"],
        LANDMARK_NAMES["right_shoulder"],
        LANDMARK_NAMES["left_elbow"],
        LANDMARK_NAMES["right_elbow"],
        LANDMARK_NAMES["left_wrist"],
        LANDMARK_NAMES["right_wrist"],
        LANDMARK_NAMES["left_hip"],
        LANDMARK_NAMES["right_hip"],
        LANDMARK_NAMES["left_knee"],
        LANDMARK_NAMES["right_knee"],
        LANDMARK_NAMES["left_ankle"],
        LANDMARK_NAMES["right_ankle"],
    ]
    return np.array([[landmarks[index].x, landmarks[index].y] for index in indices], dtype=np.float32)


@st.cache_resource(show_spinner=False)
def load_eye_cascades() -> tuple[Any, Any]:
    face_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
    return cv2.CascadeClassifier(face_path), cv2.CascadeClassifier(eye_path)


def estimate_eye_state(frame: np.ndarray) -> tuple[str, int]:
    face_cascade, eye_cascade = load_eye_cascades()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
    if len(faces) == 0:
        return "Unknown", 0

    x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
    upper_face = gray[y : y + height // 2, x : x + width]
    eyes = eye_cascade.detectMultiScale(upper_face, scaleFactor=1.1, minNeighbors=4, minSize=(18, 18))
    if len(eyes) >= 1:
        return "Open", 70
    return "Closed / not visible", 45


def estimate_breath_rate(samples: list[tuple[float, float]]) -> tuple[str, float]:
    if len(samples) < 18:
        return "Collecting", 0.0

    recent = samples[-120:]
    times = np.array([item[0] for item in recent], dtype=np.float32)
    values = np.array([item[1] for item in recent], dtype=np.float32)
    duration = float(times[-1] - times[0])
    if duration < 8:
        return "Collecting", 0.0

    values = values - np.mean(values)
    if float(np.std(values)) < 0.001:
        return "Very subtle", 0.0

    derivative = np.diff(values)
    peaks = 0
    for index in range(1, len(derivative)):
        if derivative[index - 1] > 0 and derivative[index] <= 0:
            peaks += 1

    breaths_per_min = peaks * 60 / duration
    if breaths_per_min < 4 or breaths_per_min > 35:
        return "Irregular / low confidence", breaths_per_min
    return "Rhythmic", breaths_per_min


def calculate_mind_behavior_metrics(landmarks: list[Any], frame: np.ndarray, activity: str) -> dict[str, Any]:
    now = time.time()
    points = tracked_mind_points(landmarks)
    previous = st.session_state.mind_prev_points
    movement = 0.0 if previous is None else float(np.mean(np.linalg.norm(points - previous, axis=1)) * 100)
    st.session_state.mind_prev_points = points

    motion_history = list(st.session_state.mind_motion_history)
    motion_history.append((now, movement))
    motion_history = [item for item in motion_history if now - item[0] <= 45]
    st.session_state.mind_motion_history = motion_history
    avg_motion = float(np.mean([item[1] for item in motion_history])) if motion_history else movement

    left_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["left_shoulder"])
    right_shoulder = landmark_xy(landmarks, LANDMARK_NAMES["right_shoulder"])
    left_hip = landmark_xy(landmarks, LANDMARK_NAMES["left_hip"])
    right_hip = landmark_xy(landmarks, LANDMARK_NAMES["right_hip"])
    left_wrist = landmark_xy(landmarks, LANDMARK_NAMES["left_wrist"])
    right_wrist = landmark_xy(landmarks, LANDMARK_NAMES["right_wrist"])
    nose = landmark_xy(landmarks, LANDMARK_NAMES["nose"])

    shoulder_mid = (left_shoulder + right_shoulder) / 2
    hip_mid = (left_hip + right_hip) / 2
    shoulder_width = max(0.05, float(abs(left_shoulder[0] - right_shoulder[0])))
    shoulder_tilt = float(abs(left_shoulder[1] - right_shoulder[1]))
    torso_lean = float(abs(shoulder_mid[0] - hip_mid[0]))
    head_droop = bool(nose[1] > shoulder_mid[1] - 0.12)
    looking_away_ratio = float(abs(nose[0] - shoulder_mid[0]) / shoulder_width)
    looking_away = bool(looking_away_ratio > 0.32)

    stillness_score = clamp_score(100 - avg_motion * 22)
    posture_score = clamp_score(100 - shoulder_tilt * 450 - torso_lean * 300 - (25 if head_droop else 0))
    attention_score = clamp_score(100 - looking_away_ratio * 120 - (15 if head_droop else 0))
    fidget_score = clamp_score(avg_motion * 28)

    wrist_distance = float(np.linalg.norm(left_wrist - right_wrist))
    hands_low = bool(left_wrist[1] > shoulder_mid[1] + 0.16 and right_wrist[1] > shoulder_mid[1] + 0.16)
    phone_proxy = bool(wrist_distance < shoulder_width * 0.75 and hands_low and head_droop)
    rubbing_eye_proxy = bool(
        np.linalg.norm(left_wrist - nose) < shoulder_width * 0.55
        or np.linalg.norm(right_wrist - nose) < shoulder_width * 0.55
    )

    breath_history = list(st.session_state.mind_breath_history)
    chest_y = float((shoulder_mid[1] * 0.7) + (hip_mid[1] * 0.3))
    breath_history.append((now, chest_y))
    breath_history = [item for item in breath_history if now - item[0] <= 60]
    st.session_state.mind_breath_history = breath_history
    breath_label, breath_rate = estimate_breath_rate(breath_history)

    eye_state, eye_confidence = estimate_eye_state(frame)
    drowsy = bool((eye_state != "Open" and eye_confidence > 0) or (head_droop and stillness_score > 75))
    restlessness = "High" if fidget_score > 55 else "Moderate" if fidget_score > 28 else "Low"

    focus_score = clamp_score(
        stillness_score * 0.32
        + posture_score * 0.24
        + attention_score * 0.28
        + (12 if eye_state == "Open" else 4)
        - (18 if phone_proxy else 0)
    )

    if activity in {"Meditation", "NSDR / Yoga Nidra", "Sleep restlessness"}:
        focus_score = clamp_score(stillness_score * 0.48 + posture_score * 0.22 + (100 - fidget_score) * 0.3)
    elif activity == "Breathwork":
        rhythm_bonus = 18 if breath_label == "Rhythmic" else 6
        focus_score = clamp_score(stillness_score * 0.25 + posture_score * 0.25 + rhythm_bonus + 40)
    elif activity in {"Focus / deep work", "Learning / studying", "Listening attentively"}:
        focus_score = clamp_score(focus_score)

    metrics = {
        "activity": activity,
        "focus_score": focus_score,
        "stillness_score": stillness_score,
        "posture_score": posture_score,
        "attention_score": attention_score,
        "fidget_score": fidget_score,
        "movement": round(movement, 2),
        "avg_motion": round(avg_motion, 2),
        "eye_state": eye_state,
        "eye_confidence": eye_confidence,
        "looking_away": looking_away,
        "head_droop": head_droop,
        "phone_proxy": phone_proxy,
        "rubbing_eye_proxy": rubbing_eye_proxy,
        "breath_label": breath_label,
        "breath_rate": round(breath_rate, 1),
        "drowsy": drowsy,
        "restlessness": restlessness,
        "elapsed_min": round((now - st.session_state.session_started_at) / 60, 1),
    }
    st.session_state.mind_metrics = metrics
    return metrics


def mind_behavior_suggestion(metrics: dict[str, Any]) -> str:
    if not metrics:
        return "Start camera analysis to get behavior-based suggestions."
    if metrics["phone_proxy"]:
        return "Possible phone-distraction posture. Put the phone away and reset your gaze."
    if metrics["drowsy"]:
        return "Drowsiness cue detected. Take a short walk, hydrate, or use NSDR if recovery is the goal."
    if metrics["looking_away"]:
        return "You are looking away often. Reset the screen or task directly in front of you."
    if metrics["posture_score"] < 60:
        return "Fix posture: lengthen the spine, level the shoulders, and bring the head back over the torso."
    if metrics["fidget_score"] > 55:
        return "Restlessness is high. Use 2 minutes of extended-exhale breathing."
    if metrics["focus_score"] >= 80:
        return "Strong visible focus. Continue the block and keep distractions outside reach."
    return "Stable session. Keep breathing smooth and use one clear task cue."


def draw_mind_hud(frame: np.ndarray, activity: str, metrics: dict[str, Any]) -> np.ndarray:
    lines = [
        f"{APP_NAME} | {activity}",
        f"Focus score: {metrics.get('focus_score', 0)}",
        f"Stillness: {metrics.get('stillness_score', 0)} | Posture: {metrics.get('posture_score', 0)}",
        f"Eyes: {metrics.get('eye_state', 'Unknown')} | Breath: {metrics.get('breath_label', 'Collecting')}",
    ]
    x, y = 18, 32
    for line in lines:
        cv2.putText(frame, line, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        y += 30
    return frame


def draw_pose(frame: np.ndarray, landmarks: list[Any]) -> np.ndarray:
    height, width = frame.shape[:2]
    points: dict[int, tuple[int, int]] = {}

    for index, landmark in enumerate(landmarks):
        if landmark_score(landmark) < 0.35:
            continue
        x = int(np.clip(landmark.x, 0, 1) * width)
        y = int(np.clip(landmark.y, 0, 1) * height)
        points[index] = (x, y)

    for start, end in POSE_CONNECTIONS:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], (245, 245, 245), 2, cv2.LINE_AA)

    for point in points.values():
        cv2.circle(frame, point, 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 5, (245, 245, 245), 1, cv2.LINE_AA)

    return frame


def draw_hud(frame: np.ndarray, exercise: str) -> np.ndarray:
    lines = [
        f"{APP_NAME} | {exercise}",
        f"Reps: {st.session_state.reps}",
        f"Stage: {st.session_state.stage}",
        f"Angle: {st.session_state.angle:.1f}",
    ]
    x, y = 18, 32
    for line in lines:
        cv2.putText(frame, line, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
        y += 32
    return frame


@st.cache_data(show_spinner=False)
def create_logo_image(size: int = 420, light_mode: bool = False) -> np.ndarray:
    bg = (247, 246, 241) if light_mode else (5, 5, 5)
    ink = (17, 17, 17) if light_mode else (245, 245, 245)
    soft = (210, 207, 197) if light_mode else (42, 42, 42)
    image = np.full((size, size * 2, 3), bg, dtype=np.uint8)
    stroke = max(8, size // 26)
    left = int(size * 0.14)
    top = int(size * 0.22)
    bar_width = int(size * 0.11)
    gap = int(size * 0.045)
    heights = [int(size * 0.42), int(size * 0.56), int(size * 0.68), int(size * 0.50)]

    # Original performance-band mark: minimal vertical bands with slight offset.
    for index, height in enumerate(heights):
        x = left + index * (bar_width + gap)
        y = top + int((max(heights) - height) * 0.45)
        cv2.line(image, (x, y), (x, y + height), ink, stroke, cv2.LINE_AA)
        cv2.line(image, (x + stroke, y + int(size * 0.04)), (x + stroke, y + height - int(size * 0.04)), soft, 2, cv2.LINE_AA)

    text_x = int(size * 0.78)
    text_y = int(size * 0.61)
    cv2.putText(image, "STIR", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, size / 185, ink, max(4, size // 42), cv2.LINE_AA)
    return image


def render_header(customer_name: str) -> str:
    label = f"Client: {customer_name}" if customer_name.strip() else "Client profile"
    nav_items = ["Analyzer", "Program", "Log", "Database"]
    if st.session_state.active_page not in nav_items:
        st.session_state.active_page = "Analyzer"

    logo_col, nav_col, account_col = st.columns([1.2, 2.4, 1.1], vertical_alignment="center")
    with logo_col:
        st.image(create_logo_image(420, bool(st.session_state.get("light_mode", False))), width=180)
    with nav_col:
        selected_page = st.radio(
            "Navigation",
            nav_items,
            key="active_page",
            horizontal=True,
            label_visibility="collapsed",
        )
    with account_col:
        st.caption(label)
        st.toggle("Light mode", key="light_mode")
    st.divider()
    return selected_page


def render_auth_page() -> None:
    left, center, right = st.columns([1, 1.1, 1])
    with center:
        st.image(create_logo_image(420, bool(st.session_state.get("light_mode", False))), width=220)
        st.subheader("Sign in with your STIR account")
        st.caption("One account for workout analysis, athletic training, focus tracking, and recovery.")
        st.toggle("Light mode", key="light_mode")
        with st.container(border=True):
            if st.session_state.get("auth_notice"):
                st.warning(st.session_state.auth_notice)
                st.session_state.auth_notice = ""
            auth_default_index = 1 if st.session_state.get("show_signup", False) else 0
            auth_mode = st.radio(
                "Account action",
                ["Sign In", "Sign Up"],
                index=auth_default_index,
                horizontal=True,
                label_visibility="collapsed",
                key=f"auth_mode_widget_{st.session_state.get('auth_switch_counter', 0)}",
            )
            email = st.text_input("Email", placeholder="you@example.com")
            password = st.text_input("Password", type="password")
            name = ""
            confirm_password = ""
            if auth_mode == "Sign Up":
                name = st.text_input("Name", placeholder="Your name")
                confirm_password = st.text_input("Confirm password", type="password")

            primary_label = "Sign in with Email" if auth_mode == "Sign In" else "Create STIR Account"
            if st.button(primary_label, width="stretch"):
                handle_auth_submit(auth_mode, email, name, password, confirm_password)

            if auth_mode == "Sign In":
                st.caption("Don't have an account? Choose Sign Up above.")
            else:
                st.caption("Already have an account? Choose Sign In above.")


def is_valid_email(email: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email.strip()))


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    resolved_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), resolved_salt.encode("utf-8"), 160_000)
    return digest.hex(), resolved_salt


def verify_password(password: str, stored_hash: str, stored_salt: str) -> bool:
    if not password or not stored_hash or not stored_salt:
        return False
    candidate_hash, _ = hash_password(password, stored_salt)
    return hmac.compare_digest(candidate_hash, stored_hash)


def fetch_user(email: str) -> dict[str, Any] | None:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    return dict(row) if row else None


def create_or_update_user(email: str, name: str, password: str) -> dict[str, Any]:
    init_database()
    normalized_email = email.strip().lower()
    clean_name = name.strip() or normalized_email.split("@", 1)[0].replace(".", " ").title()
    timestamp = datetime.now().isoformat(timespec="seconds")
    existing = fetch_user(normalized_email)
    password_hash, password_salt = hash_password(password)
    with sqlite3.connect(DB_PATH) as conn:
        if existing:
            conn.execute(
                """
                UPDATE users
                SET name = ?, password_hash = ?, password_salt = ?, last_login_at = ?
                WHERE email = ?
                """,
                (clean_name, password_hash, password_salt, timestamp, normalized_email),
            )
        else:
            conn.execute(
                """
                INSERT INTO users (email, name, password_hash, password_salt, created_at, last_login_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (normalized_email, clean_name, password_hash, password_salt, timestamp, timestamp),
            )
    return fetch_user(normalized_email) or {
        "email": normalized_email,
        "name": clean_name,
        "created_at": timestamp,
        "last_login_at": timestamp,
    }


def sign_in_user(user: dict[str, Any]) -> None:
    st.session_state.authenticated = True
    st.session_state.user_id = int(user["id"])
    st.session_state.user_email = user["email"]
    st.session_state.user_name = user["name"]
    st.session_state.database_status = f"Connected to {DB_PATH.name}"
    st.rerun()


def handle_auth_submit(auth_mode: str, email: str, name: str, password: str, confirm_password: str = "") -> None:
    normalized_email = email.strip().lower()
    if not is_valid_email(normalized_email):
        st.error("Enter a valid email address.")
        return
    if len(password) < 8:
        st.error("Password must be at least 8 characters.")
        return

    existing = fetch_user(normalized_email)
    if auth_mode == "Sign In":
        if existing is None:
            st.session_state.auth_notice = "Account does not exist. Create a new account below."
            st.session_state.show_signup = True
            st.session_state.auth_switch_counter = int(st.session_state.get("auth_switch_counter", 0)) + 1
            st.rerun()
            return
        if not verify_password(password, existing.get("password_hash", ""), existing.get("password_salt", "")):
            st.error("Incorrect password.")
            return
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "UPDATE users SET last_login_at = ? WHERE id = ?",
                (datetime.now().isoformat(timespec="seconds"), int(existing["id"])),
            )
        st.session_state.show_signup = False
        sign_in_user(fetch_user(normalized_email) or existing)
        return

    if password != confirm_password:
        st.error("Passwords do not match.")
        return
    if existing is not None and existing.get("password_hash"):
        st.warning("An account already exists for this email. Sign in instead.")
        return

    user = create_or_update_user(normalized_email, name, password)
    st.session_state.show_signup = False
    sign_in_user(user)


def render_logout() -> None:
    if st.sidebar.button("Sign out", width="stretch"):
        st.session_state.authenticated = False
        st.session_state.user_id = None
        st.session_state.user_email = ""
        st.session_state.user_name = ""
        st.rerun()


def render_metric_grid(cards: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(cards))
    for column, (label, value, helper) in zip(columns, cards):
        with column:
            st.metric(label, value)
            st.caption(helper)


def render_feedback(title: str, body: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(body)


def section_label(text: str) -> None:
    st.caption(text.upper())


def render_plan(day_key: str, customer: str, target_sets: int) -> None:
    rows = program_table_rows(day_key, customer, target_sets)
    if day_key in DAY_NOTES:
        st.info(DAY_NOTES[day_key])
    st.dataframe(
        dataframe_from_rows(
            rows,
            ["Order", "Block", "Exercise", "Target sets", "Sets done", "Reps done", "Status"],
        ),
        width="stretch",
        hide_index=True,
    )


def build_log_row(
    profile: dict[str, Any],
    guidance: dict[str, str],
    bmi: float,
    day_key: str,
    block: str,
    exercise: str,
    sets: int,
    reps: int,
    weight: float,
    duration: int,
    rpe: int,
    notes: str,
    source: str = "Manual",
    session_id: str = "",
) -> dict[str, Any]:
    suggestion = summarize_set_suggestion(reps, sets, rpe, guidance)
    timestamp = datetime.now().isoformat(timespec="seconds")
    return {
        "user_id": current_user_id(),
        "timestamp": timestamp,
        "customer": profile["customer_name"],
        "day": day_key,
        "block": block,
        "exercise": exercise,
        "sets": sets,
        "reps": reps,
        "weight_kg": weight,
        "duration_min": duration,
        "rpe": rpe,
        "bmi": round(bmi, 1),
        "readiness": guidance["readiness"],
        "suggestion": suggestion,
        "notes": notes,
        "source": source,
        "session_id": session_id,
        "updated_at": timestamp,
    }


def auto_save_camera_reps(
    profile: dict[str, Any],
    guidance: dict[str, str],
    bmi: float,
    day_key: str,
    block: str,
    exercise: str,
) -> None:
    session_key = (
        f"{profile['customer_name']}|{day_key}|{exercise}|"
        f"{int(st.session_state.session_started_at)}"
    )
    if st.session_state.camera_session_key != session_key:
        st.session_state.camera_session_key = session_key
        st.session_state.camera_log_id = None
        st.session_state.last_auto_saved_reps = 0

    reps = int(st.session_state.reps)
    if reps <= 0 or reps == int(st.session_state.last_auto_saved_reps):
        return

    duration_min = int(max(0, round((time.time() - st.session_state.session_started_at) / 60)))
    notes = (
        "Auto-saved from analyzer. "
        f"Stage: {st.session_state.stage}. Angle/score: {st.session_state.angle:.1f}."
    )
    suggestion = summarize_set_suggestion(reps, 1, 7, guidance)

    if st.session_state.camera_log_id is None:
        row = build_log_row(
            profile=profile,
            guidance=guidance,
            bmi=bmi,
            day_key=day_key,
            block=block,
            exercise=f"{exercise} ({infer_camera_exercise(exercise)} camera count)",
            sets=1,
            reps=reps,
            weight=0.0,
            duration=duration_min,
            rpe=7,
            notes=notes,
            source="Camera analyzer",
            session_id=session_key,
        )
        st.session_state.camera_log_id = insert_log(row)
    else:
        update_camera_log(st.session_state.camera_log_id, reps, duration_min, suggestion, notes)

    st.session_state.last_auto_saved_reps = reps
    st.session_state.logs = fetch_logs()


def save_uploaded_video_to_temp(uploaded_video: Any) -> Path:
    suffix = Path(uploaded_video.name or "uploaded_video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_video.getbuffer())
        return Path(temp_file.name)


def open_video_capture_from_upload(uploaded_video: Any) -> tuple[cv2.VideoCapture | None, Path | None, str]:
    if uploaded_video is None:
        return None, None, "Upload a video file first."
    try:
        temp_path = save_uploaded_video_to_temp(uploaded_video)
        cap = cv2.VideoCapture(str(temp_path))
    except Exception as exc:
        return None, None, f"Could not read uploaded video: {exc}"
    if not cap.isOpened():
        temp_path.unlink(missing_ok=True)
        return None, None, "Uploaded video could not be opened. Try MP4, MOV, AVI, or WebM."
    return cap, temp_path, ""


def capture_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if not math.isfinite(fps) or fps <= 1:
        return 24.0
    return min(60.0, max(6.0, fps))


def render_camera(
    profile: dict[str, Any],
    guidance: dict[str, str],
    bmi: float,
    day_key: str,
    block: str,
    selected_camera_exercise: str,
    camera_index: int,
    mirror_mode: bool,
    detection_confidence: float,
    presence_confidence: float,
    tracking_confidence: float,
) -> None:
    if st.session_state.last_exercise != selected_camera_exercise:
        st.session_state.last_exercise = selected_camera_exercise
        reset_analyzer()

    section_label("Workout camera")
    top_cols = st.columns([1, 1, 1, 1])
    top_cols[0].metric("Reps", st.session_state.reps)
    top_cols[1].metric("Stage", st.session_state.stage)
    top_cols[2].metric("Angle", f"{st.session_state.angle:.1f}")
    top_cols[3].metric("Duration", readable_duration(st.session_state.session_started_at))
    st.caption("This shared camera panel is used by workout coaching, athletic skill analysis, and mental tracking.")

    if MEDIAPIPE_IMPORT_ERROR is not None:
        st.error(
            "MediaPipe could not import. Run with Python 3.13 on this machine: "
            "py -3.13 -m streamlit run app.py"
        )
        return

    model_ready, model_message = ensure_pose_model()
    if not model_ready:
        st.error(model_message)
        return

    input_source = st.radio("Video source", ["Live camera", "Upload video"], horizontal=True, key="workout_video_source")
    uploaded_video = None
    process_uploaded_video = False
    if input_source == "Live camera":
        camera_on = st.toggle("Camera", value=False, help="Turn on the webcam analyzer.")
        if not camera_on:
            st.info("Camera is off. Turn it on to start live rep counting.")
            return
    else:
        uploaded_video = st.file_uploader(
            "Upload workout video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key="workout_uploaded_video",
        )
        process_uploaded_video = st.button("Play uploaded video and count reps", width="stretch")
        camera_on = bool(uploaded_video is not None and process_uploaded_video)
        if uploaded_video is None:
            st.info("Upload a workout video to play it here and count reps from it.")
            return
        if not process_uploaded_video:
            st.video(uploaded_video)
            st.caption("Press Play uploaded video and count reps to run the analyzer on this file.")
            return

    frame_slot = st.empty()
    live_metrics_slot = st.empty()
    feedback_slot = st.empty()

    try:
        landmarker = load_pose_landmarker(
            str(MODEL_PATH), detection_confidence, presence_confidence, tracking_confidence
        )
    except Exception as exc:
        st.error("Pose model failed to start. Restart the app and check that the model file is available.")
        return

    temp_video_path: Path | None = None
    if input_source == "Live camera":
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            st.error(f"Camera index {camera_index} could not be opened. Try 1 or 2 for an external webcam.")
            return
        playback_delay = 0.01
    else:
        cap, temp_video_path, upload_error = open_video_capture_from_upload(uploaded_video)
        if cap is None:
            st.error(upload_error)
            return
        fps = capture_fps(cap)
        playback_delay = min(0.04, max(0.005, 1.0 / fps))
        reset_analyzer()

    started_at = time.time()
    frame_count = 0

    try:
        while camera_on:
            ok, frame = cap.read()
            if not ok:
                if input_source == "Live camera":
                    st.error("Camera frame could not be read.")
                else:
                    st.success(f"Video finished. Counted {st.session_state.reps} reps.")
                break

            if mirror_mode and input_source == "Live camera":
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                reps, stage, angle, feedback = evaluate_exercise(selected_camera_exercise, landmarks)
                st.session_state.reps = reps
                st.session_state.stage = stage
                st.session_state.angle = angle
                st.session_state.feedback = feedback
                auto_save_camera_reps(profile, guidance, bmi, day_key, block, selected_camera_exercise)
                frame = draw_pose(frame, landmarks)
            else:
                st.session_state.feedback = "No full-body pose detected. Step back and improve lighting."

            frame = draw_hud(frame, selected_camera_exercise)
            frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")

            with live_metrics_slot.container():
                cols = st.columns([1, 1, 1, 1])
                cols[0].metric("Reps", st.session_state.reps)
                cols[1].metric("Stage", st.session_state.stage)
                cols[2].metric("Angle", f"{st.session_state.angle:.1f}")
                cols[3].metric("Duration", readable_duration(st.session_state.session_started_at))

            with feedback_slot.container():
                render_feedback("Posture feedback", st.session_state.feedback)

            frame_count += 1
            time.sleep(playback_delay if input_source == "Upload video" else 0.01 if frame_count % 3 == 0 else 0)
    finally:
        cap.release()
        if temp_video_path is not None:
            temp_video_path.unlink(missing_ok=True)


def save_latest_mind_analysis(profile: dict[str, Any], guidance: dict[str, str], activity: str) -> None:
    metrics = st.session_state.mind_metrics
    if not metrics:
        st.warning("No mind analysis available yet. Start the mind camera first.")
        return

    suggestion = mind_behavior_suggestion(metrics)
    notes = (
        f"Camera-visible behavior only. "
        f"Focus score {metrics['focus_score']}; stillness {metrics['stillness_score']}; "
        f"posture {metrics['posture_score']}; attention {metrics['attention_score']}; "
        f"fidget {metrics['fidget_score']}; eyes {metrics['eye_state']}; "
        f"breath {metrics['breath_label']} {metrics['breath_rate']} bpm; "
        f"looking away {metrics['looking_away']}; phone proxy {metrics['phone_proxy']}; "
        f"drowsy {metrics['drowsy']}."
    )
    insert_mind_log(
        {
            "user_id": current_user_id(),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "customer": profile["customer_name"],
            "session_type": f"Camera {activity}",
            "protocol": "Behavior tracker",
            "duration_min": max(1, int(metrics.get("elapsed_min", 1))),
            "mood_before": 5,
            "mood_after": 5,
            "stress_before": 5,
            "stress_after": 5,
            "suggestion": suggestion,
            "notes": notes,
        }
    )
    st.success("Mind-state camera analysis saved locally.")


def render_mind_camera(
    profile: dict[str, Any],
    guidance: dict[str, str],
    activity: str,
    camera_index: int,
    mirror_mode: bool,
    detection_confidence: float,
    presence_confidence: float,
    tracking_confidence: float,
) -> None:
    section_label("Mental camera")
    st.info(
        "This estimates visible behavior only. It does not measure brain activity, dopamine, memory, mood, or true internal calm."
    )

    metrics = st.session_state.mind_metrics
    render_metric_grid(
        [
            ("Focus score", str(metrics.get("focus_score", 0)), "Behavior-based estimate"),
            ("Stillness", str(metrics.get("stillness_score", 0)), "Movement reduction and fidgeting"),
            ("Posture", str(metrics.get("posture_score", 0)), "Shoulder, head, and torso alignment"),
            ("Breath", metrics.get("breath_label", "Collecting"), f"{metrics.get('breath_rate', 0)} bpm proxy"),
        ]
    )

    save_col, reset_col = st.columns([1, 1])
    if save_col.button("Save latest mind analysis", width="stretch"):
        save_latest_mind_analysis(profile, guidance, activity)
    if reset_col.button("Reset mind tracker", width="stretch"):
        st.session_state.mind_prev_points = None
        st.session_state.mind_motion_history = []
        st.session_state.mind_breath_history = []
        st.session_state.mind_metrics = {}
        st.success("Mind tracker reset.")

    if MEDIAPIPE_IMPORT_ERROR is not None:
        st.error(
            "MediaPipe could not import. Run with Python 3.13 on this machine: "
            "py -3.13 -m streamlit run app.py"
        )
        return

    model_ready, model_message = ensure_pose_model()
    if not model_ready:
        st.error(model_message)
        return

    input_source = st.radio("Video source", ["Live camera", "Upload video"], horizontal=True, key="mind_video_source")
    uploaded_video = None
    process_uploaded_video = False
    if input_source == "Live camera":
        camera_on = st.toggle("Mind camera", value=False, help="Turn on camera behavior analysis.")
        if not camera_on:
            st.caption("Turn on Mind camera to estimate stillness, posture, distraction, drowsiness, and breathing rhythm.")
            return
    else:
        uploaded_video = st.file_uploader(
            "Upload mental/focus video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key="mind_uploaded_video",
        )
        process_uploaded_video = st.button("Play uploaded video and analyze behavior", width="stretch")
        camera_on = bool(uploaded_video is not None and process_uploaded_video)
        if uploaded_video is None:
            st.info("Upload a mental/focus video to play it here and analyze visible behavior.")
            return
        if not process_uploaded_video:
            st.video(uploaded_video)
            st.caption("Press Play uploaded video and analyze behavior to run the mental tracker on this file.")
            return

    frame_slot = st.empty()
    metrics_slot = st.empty()
    feedback_slot = st.empty()

    try:
        landmarker = load_pose_landmarker(
            str(MODEL_PATH), detection_confidence, presence_confidence, tracking_confidence
        )
    except Exception:
        st.error("Pose model failed to start. Restart the app and check that the model file is available.")
        return

    temp_video_path: Path | None = None
    if input_source == "Live camera":
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            st.error(f"Camera index {camera_index} could not be opened. Try 1 or 2 for an external webcam.")
            return
        playback_delay = 0.02
    else:
        cap, temp_video_path, upload_error = open_video_capture_from_upload(uploaded_video)
        if cap is None:
            st.error(upload_error)
            return
        fps = capture_fps(cap)
        playback_delay = min(0.05, max(0.005, 1.0 / fps))
        st.session_state.mind_prev_points = None
        st.session_state.mind_motion_history = []
        st.session_state.mind_breath_history = []

    try:
        while camera_on:
            ok, frame = cap.read()
            if not ok:
                if input_source == "Live camera":
                    st.error("Camera frame could not be read.")
                else:
                    st.success("Video finished. Mental analysis updated from the uploaded file.")
                break

            if mirror_mode and input_source == "Live camera":
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                metrics = calculate_mind_behavior_metrics(landmarks, frame, activity)
                frame = draw_pose(frame, landmarks)
                frame = draw_mind_hud(frame, activity, metrics)
                feedback = mind_behavior_suggestion(metrics)
            else:
                feedback = "No full-body pose detected. Keep face and upper body visible."
                metrics = st.session_state.mind_metrics

            frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
            with metrics_slot.container():
                cols = st.columns([1, 1, 1, 1])
                cols[0].metric("Focus", metrics.get("focus_score", 0))
                cols[1].metric("Stillness", metrics.get("stillness_score", 0))
                cols[2].metric("Fidget", metrics.get("fidget_score", 0))
                cols[3].metric("Eyes", metrics.get("eye_state", "Unknown"))

            with feedback_slot.container():
                render_feedback("Mind tracker suggestion", feedback)

            time.sleep(playback_delay)
    finally:
        cap.release()
        if temp_video_path is not None:
            temp_video_path.unlink(missing_ok=True)


def sidebar_profile() -> dict[str, Any]:
    st.sidebar.markdown("## STIR")
    st.sidebar.caption("Client profile and analyzer controls")
    if st.session_state.user_email:
        st.sidebar.caption(f"Signed in as {st.session_state.user_email}")

    with st.sidebar.expander("Customer profile", expanded=True):
        default_customer = st.session_state.user_name or "Client 01"
        customer_name = st.text_input("Customer name", value=default_customer)
        age = st.number_input("Age", min_value=10, max_value=90, value=24, step=1)
        height_cm = st.number_input("Height (cm)", min_value=90.0, max_value=230.0, value=175.0, step=0.5)
        weight_kg = st.number_input("Weight (kg)", min_value=25.0, max_value=250.0, value=75.0, step=0.5)
        goal = st.selectbox("Goal", ["Muscle gain", "Fat loss", "Strength", "Maintenance"])
        experience = st.selectbox("Training level", ["Beginner", "Intermediate", "Advanced"], index=1)
        mind_goal = st.selectbox("Mind goal", ["Focus", "Stress relief", "Sleep", "Confidence", "Recovery"])
        sleep_hours = st.slider("Sleep last night", 0.0, 12.0, 7.0, 0.5)
        soreness = st.slider("Soreness", 0, 10, 3)
        energy = st.slider("Energy", 0, 10, 7)
        injury_notes = st.text_area("Injury or limitation notes", value="", height=80)

    with st.sidebar.expander("Shared camera controls", expanded=True):
        focus_options = training_focus_options()
        current_label = training_focus_label(
            st.session_state.active_day if st.session_state.active_day in WORKOUT_PLAN else default_day_key(),
        )
        focus_labels = [label for label, _ in focus_options]
        current_focus_index = focus_labels.index(current_label) if current_label in focus_labels else 0
        selected_focus = st.selectbox(
            "Training focus",
            focus_labels,
            index=current_focus_index,
            help="Choose the workout day and body-part specialization.",
        )
        selected_day = parse_training_focus(selected_focus)
        st.session_state.active_day = selected_day
        st.caption(f"Specialized for {day_specialization(selected_day)}. Athletic analyzers are selected inside Analyzer exercise.")
        sidebar_readiness = f"{readiness_score(sleep_hours, soreness, energy)}/100 - {readiness_label(readiness_score(sleep_hours, soreness, energy))}"
        target_sets = target_sets_for_profile(experience, sidebar_readiness)
        show_full_library = st.toggle("Show full exercise library", value=False)
        analyzer_exercises = analyzer_exercises_for_day(selected_day, show_full_library)
        suggested_exercise = next_pending_exercise(selected_day, customer_name, target_sets)
        default_exercise = suggested_exercise if suggested_exercise in analyzer_exercises else analyzer_exercises[0]
        selected_camera_exercise = st.selectbox(
            "Analyzer exercise",
            analyzer_exercises,
            index=analyzer_exercises.index(default_exercise),
            help="This shared camera is available to workout coaching and athletic analysis.",
        )
        primary_sport = sport_for_exercise(
            selected_camera_exercise,
            st.session_state.primary_sport if st.session_state.primary_sport in SPORT_PROGRAMS else default_primary_sport(),
        )
        st.session_state.primary_sport = primary_sport
        sport_caption = f"Selected: {primary_sport} full ability analyzer" if is_sport_exercise(selected_camera_exercise) else "Athletic analyzers are available in this same exercise selector."
        st.caption(f"Next recommended: {suggested_exercise}. {sport_caption}")
        camera_index = st.number_input("Camera index", min_value=0, max_value=5, value=0, step=1)
        mirror_mode = st.toggle("Mirror mode", value=True)
        detection_confidence = st.slider("Detection confidence", 0.10, 0.95, 0.50, 0.05)
        presence_confidence = st.slider("Presence confidence", 0.10, 0.95, 0.50, 0.05)
        tracking_confidence = st.slider("Tracking confidence", 0.10, 0.95, 0.50, 0.05)

    with st.sidebar.expander("Database", expanded=False):
        st.caption(st.session_state.database_status)
        st.caption(f"{len(fetch_logs())} saved workout entries")

    if st.sidebar.button("Reset analyzer", width="stretch"):
        reset_analyzer()

    render_logout()

    return {
        "customer_name": customer_name,
        "age": age,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "goal": goal,
        "experience": experience,
        "primary_sport": primary_sport,
        "mind_goal": mind_goal,
        "sleep_hours": sleep_hours,
        "soreness": soreness,
        "energy": energy,
        "injury_notes": injury_notes,
        "active_day": selected_day,
        "target_sets": target_sets,
        "camera_exercise": selected_camera_exercise,
        "camera_index": int(camera_index),
        "mirror_mode": mirror_mode,
        "detection_confidence": detection_confidence,
        "presence_confidence": presence_confidence,
        "tracking_confidence": tracking_confidence,
    }


def render_coach_panel(profile: dict[str, Any], guidance: dict[str, str]) -> None:
    day_key = profile["active_day"]
    exercise = profile["camera_exercise"]
    sport = sport_for_exercise(exercise, profile["primary_sport"])
    sport_plan = SPORT_PROGRAMS[sport]
    target_sets = int(profile["target_sets"])
    rows = program_table_rows(day_key, profile["customer_name"], target_sets)
    integrated_rows = integrated_today_rows(day_key, sport, profile["customer_name"], target_sets)
    current_work = sport_drill_for_exercise(exercise)
    current_index = len(rows) + 1 if is_sport_exercise(exercise) else next((int(row["Order"]) for row in integrated_rows if row["Work"] == current_work), 1)
    next_exercise = next_pending_exercise(day_key, profile["customer_name"], target_sets)
    block = block_for_exercise(day_key, exercise)
    completed = sum(1 for row in rows if int(row["Sets done"]) >= target_sets)
    total = len(integrated_rows)

    render_metric_grid(
        [
            ("Day", day_key.split(" - ", 1)[0], day_key.split(" - ", 1)[1] if " - " in day_key else day_key),
            ("Current step", f"{current_index}/{total}", current_work),
            ("Athletic analyzer", sport, sport_plan["focus"]),
            ("Completed", f"{completed}/{len(rows)}", "Strength work based on local database records"),
        ]
    )
    if is_sport_exercise(exercise):
        render_feedback(
            "Coach instruction",
            f"Start {sport}. {exercise_cue(exercise)} This single analyzer covers the full ability set and is matched with {day_specialization(day_key)}.",
        )
        render_feedback("Next move", f"After this ability block, return to {next_exercise} or keep the same analyzer selected for another skill round.")
    else:
        render_feedback(
            "Coach instruction",
            f"Start {exercise} in the {block} block. {exercise_cue(exercise)} Then choose one athletic analyzer from Analyzer exercise if skill work is next.",
        )
        render_feedback("Next move", f"After this set, continue with {next_exercise}, then use {sport} in Analyzer exercise for skill work.")
    render_feedback("Today adjustment", f"{guidance['intensity']} {guidance['recovery']}")
    section_label("Today arranged for you")
    st.dataframe(
        dataframe_from_rows(
            integrated_rows,
            ["Order", "Track", "Block", "Work", "Prescription", "Progress", "Status", "Coach cue"],
        ),
        width="stretch",
        hide_index=True,
    )

    section_label("Save skill work from today's plan")
    drill_options = [drill for drill, _, _ in sport_plan["drills"]]
    default_drill = sport_drill_for_exercise(exercise) if is_sport_exercise(exercise) else drill_options[0]
    default_drill_index = drill_options.index(default_drill) if default_drill in drill_options else 0
    selected_drill = st.selectbox(
        "Completed ability",
        drill_options,
        index=default_drill_index,
        key="integrated_sport_drill",
    )
    d1, d2 = st.columns([1, 1])
    duration = d1.number_input("Skill minutes", min_value=1, max_value=240, value=20, step=1, key="integrated_sport_minutes")
    intensity = d2.slider("Skill intensity", min_value=1, max_value=10, value=7, key="integrated_sport_intensity")
    notes = st.text_input("Skill notes", value="", key="integrated_sport_notes")
    if st.button("Save skill work", width="stretch"):
        suggestion = sports_session_suggestion(sport, intensity, guidance)
        insert_sports_log(
            {
                "user_id": current_user_id(),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "customer": profile["customer_name"],
                "sport": sport,
                "drill": selected_drill,
                "duration_min": duration,
                "intensity": intensity,
                "suggestion": suggestion,
                "notes": notes,
            }
        )
        st.success("Skill work saved inside today's plan.")


def sports_session_suggestion(sport: str, intensity: int, guidance: dict[str, str]) -> str:
    if "Recover" in guidance["readiness"] or intensity >= 9:
        return f"{sport}: keep skill crisp, lower impact, and finish with extra mobility."
    if intensity <= 5:
        return f"{sport}: add one quality drill round or increase speed slightly next time."
    return f"{sport}: solid session. Keep the best drill quality and progress one variable next time."


def recommended_mind_session(profile: dict[str, Any]) -> tuple[str, str]:
    goal = profile["mind_goal"]
    if goal == "Sleep" or profile["sleep_hours"] < 6:
        return "Sleep wind-down", "Extended exhale"
    if goal == "Stress relief" or profile["soreness"] >= 7:
        return "Stress downshift", "Physiological sigh"
    if goal == "Confidence":
        return "Confidence builder", "Box breathing"
    if goal == "Recovery":
        return "Stress downshift", "Extended exhale"
    if profile["energy"] <= 4:
        return "Pre-workout priming", "Energizing cadence"
    return "Focus reset", "Box breathing"


def mind_session_suggestion(
    mood_before: int,
    mood_after: int,
    stress_before: int,
    stress_after: int,
    guidance: dict[str, str],
) -> str:
    mood_change = mood_after - mood_before
    stress_drop = stress_before - stress_after
    if stress_drop >= 3 or mood_change >= 2:
        return "Strong response. Save this protocol as a go-to before training or sleep."
    if stress_after >= 7:
        return f"Stress is still high. Keep the next session light. {guidance['recovery']}"
    if mood_after <= 4:
        return "Mood is still low. Use a short walk, hydration, and an easier training target today."
    return "Good reset. Repeat daily for consistency and better self-regulation."


def breathwork_total_minutes(protocol: str, rounds: int) -> int:
    pattern = BREATHWORK_PROTOCOLS[protocol]["pattern"]
    total_seconds = sum(seconds for _, seconds in pattern) * rounds
    return max(1, round(total_seconds / 60))


def render_agent_tab(profile: dict[str, Any], guidance: dict[str, str], bmi: float) -> None:
    section_label("Coach agent")
    day_key = profile["active_day"]
    target_sets = int(profile["target_sets"])
    next_exercise = next_pending_exercise(day_key, profile["customer_name"], target_sets)
    sport = profile["primary_sport"]
    sport_plan = SPORT_PROGRAMS[sport]
    mind_session, protocol = recommended_mind_session(profile)

    render_metric_grid(
        [
            ("Client", profile["customer_name"], f"BMI {bmi:.1f} - {bmi_label(bmi)}"),
            ("Workout", day_key, f"Next: {next_exercise}"),
            ("Athletic", sport, sport_plan["focus"]),
            ("Mind", mind_session, f"Use {protocol}"),
        ]
    )

    if "Recover" in guidance["readiness"]:
        training_load = "Reduce load, skip max effort, and make the session technique focused."
    elif "Moderate" in guidance["readiness"]:
        training_load = "Train normally, but keep the heaviest set submaximal and rest longer."
    else:
        training_load = "Push quality work. Progress reps, load, range, or speed if form stays clean."

    daily_steps = [
        {
            "Step": 1,
            "Phase": "Check-in",
            "Action": f"Readiness is {guidance['readiness']}. {training_load}",
        },
        {
            "Step": 2,
            "Phase": "Mind primer",
            "Action": f"Do {mind_session} with {protocol} before training.",
        },
        {
            "Step": 3,
            "Phase": "Warmup",
            "Action": "Use 8 minutes of dynamic mobility, breathing, and light movement.",
        },
        {
            "Step": 4,
            "Phase": "Strength",
            "Action": f"Start with {next_exercise}. Target {target_sets} working sets.",
        },
        {
            "Step": 5,
            "Phase": "Skill work",
            "Action": f"Pick {sport} in Analyzer exercise and let STIR read its full ability set.",
        },
        {
            "Step": 6,
            "Phase": "Recovery",
            "Action": f"{guidance['recovery']} Log habits, mind work, and training before closing.",
        },
    ]
    st.dataframe(
        dataframe_from_rows(daily_steps, ["Step", "Phase", "Action"]),
        width="stretch",
        hide_index=True,
    )

    left, right = st.columns([1, 1])
    with left:
        render_feedback("Body personalization", guidance["body_note"])
        render_feedback("Goal direction", guidance["priority"])
    with right:
        render_feedback("Today cue", exercise_cue(next_exercise))
        render_feedback("Recovery cue", "End with slow nasal breathing and note what to improve next session.")


def render_mind_tab(profile: dict[str, Any], guidance: dict[str, str]) -> None:
    section_label("Mind, meditation, recovery")
    recommended_session, recommended_protocol = recommended_mind_session(profile)
    session_names = list(MIND_SESSIONS.keys())
    protocol_names = list(BREATHWORK_PROTOCOLS.keys())
    session = st.selectbox(
        "Guided session",
        session_names,
        index=session_names.index(recommended_session),
    )
    protocol = st.selectbox(
        "Breathwork protocol",
        protocol_names,
        index=protocol_names.index(recommended_protocol),
    )
    rounds = st.slider("Breath rounds", min_value=3, max_value=30, value=8)

    session_data = MIND_SESSIONS[session]
    protocol_data = BREATHWORK_PROTOCOLS[protocol]
    duration_min = breathwork_total_minutes(protocol, rounds)
    pattern_rows = [
        {"Step": index, "Action": action, "Seconds": seconds}
        for index, (action, seconds) in enumerate(protocol_data["pattern"], start=1)
    ]

    render_metric_grid(
        [
            ("Recommended", session, session_data["goal"]),
            ("Breathing", protocol, protocol_data["best_for"]),
            ("Duration", f"{duration_min} min", f"{rounds} rounds"),
            ("Recovery", guidance["readiness"], guidance["recovery"]),
        ]
    )

    left, right = st.columns([1, 1])
    with left:
        render_feedback("Guided steps", session_data["steps"])
        st.dataframe(
            dataframe_from_rows(pattern_rows, ["Step", "Action", "Seconds"]),
            width="stretch",
            hide_index=True,
        )
    with right:
        render_feedback(
            "Daily mind-body prescription",
            "Do breathwork before hard training, a short focus reset before deep work, and sleep wind-down on low sleep days.",
        )
        render_feedback(
            "Performance cue",
            "Choose one controllable cue for the next session: posture, breath, tempo, or calm focus.",
        )

    section_label("Save mind session")
    c1, c2, c3, c4 = st.columns(4)
    mood_before = c1.slider("Mood before", 1, 10, 6)
    mood_after = c2.slider("Mood after", 1, 10, 7)
    stress_before = c3.slider("Stress before", 1, 10, 5)
    stress_after = c4.slider("Stress after", 1, 10, 3)
    mind_notes = st.text_area("Mind notes", value="", height=80)

    if st.button("Save mind session", width="stretch"):
        suggestion = mind_session_suggestion(mood_before, mood_after, stress_before, stress_after, guidance)
        insert_mind_log(
            {
                "user_id": current_user_id(),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "customer": profile["customer_name"],
                "session_type": session,
                "protocol": protocol,
                "duration_min": duration_min,
                "mood_before": mood_before,
                "mood_after": mood_after,
                "stress_before": stress_before,
                "stress_after": stress_after,
                "suggestion": suggestion,
                "notes": mind_notes,
            }
        )
        st.success("Mind session saved locally.")

    section_label("Habit tracker")
    completed_habits = st.multiselect("Completed today", HABIT_OPTIONS, default=[])
    habit_notes = st.text_input("Habit notes", value="")
    if st.button("Save habits", width="stretch"):
        today = datetime.now().date().isoformat()
        timestamp = datetime.now().isoformat(timespec="seconds")
        for habit in completed_habits:
            insert_habit_log(
                {
                    "user_id": current_user_id(),
                    "entry_date": today,
                    "timestamp": timestamp,
                    "customer": profile["customer_name"],
                    "habit": habit,
                    "status": "Done",
                    "notes": habit_notes,
                }
            )
        st.success(f"Saved {len(completed_habits)} habits locally.")

    mind_logs = fetch_table("mind_logs", limit=100)
    habit_logs = fetch_table("habit_logs", limit=100)
    col_mind, col_habit = st.columns([1, 1])
    with col_mind:
        section_label("Mind history")
        st.dataframe(
            dataframe_from_rows(
                mind_logs,
                [
                    "timestamp",
                    "session_type",
                    "protocol",
                    "duration_min",
                    "mood_before",
                    "mood_after",
                    "stress_before",
                    "stress_after",
                    "suggestion",
                ],
            ),
            width="stretch",
            hide_index=True,
        )
    with col_habit:
        section_label("Habit history")
        st.dataframe(
            dataframe_from_rows(habit_logs, ["entry_date", "habit", "status", "notes"]),
            width="stretch",
            hide_index=True,
        )


def render_workout_analyzer_mode(profile: dict[str, Any], guidance: dict[str, str], bmi: float) -> None:
    active_day = profile["active_day"]
    active_block = block_for_exercise(active_day, profile["camera_exercise"])
    left, right = st.columns([1.45, 1])
    with left:
        render_camera(
            profile=profile,
            guidance=guidance,
            bmi=bmi,
            day_key=active_day,
            block=active_block,
            selected_camera_exercise=profile["camera_exercise"],
            camera_index=profile["camera_index"],
            mirror_mode=profile["mirror_mode"],
            detection_confidence=profile["detection_confidence"],
            presence_confidence=profile["presence_confidence"],
            tracking_confidence=profile["tracking_confidence"],
        )
    with right:
        section_label("Workout and athletic coach")
        render_coach_panel(profile, guidance)
        render_feedback("Live feedback", st.session_state.feedback)
        render_feedback("Body-based adjustment", guidance["body_note"])
        render_feedback("Recovery suggestion", guidance["recovery"])


def render_mind_tracker_mode(profile: dict[str, Any], guidance: dict[str, str]) -> None:
    section_label("Mental")
    activities = list(MIND_ACTIVITIES.keys())
    default_index = activities.index(st.session_state.mind_activity) if st.session_state.mind_activity in activities else 0
    activity = st.selectbox("Mind activity", activities, index=default_index)
    st.session_state.mind_activity = activity

    render_feedback(
        "Important",
        "Camera analysis estimates visible behavior only. It cannot directly measure memory, dopamine, real focus, calmness, neuroplasticity, or exact mood.",
    )

    left, right = st.columns([1, 1])
    with left:
        section_label("Camera can estimate")
        track_rows = [
            {"Activity": name, "Camera": data["camera"], "What it tracks": data["tracks"]}
            for name, data in MIND_ACTIVITIES.items()
        ]
        st.dataframe(
            dataframe_from_rows(track_rows, ["Activity", "Camera", "What it tracks"]),
            width="stretch",
            hide_index=True,
        )
    with right:
        section_label("Not directly trackable")
        st.dataframe(
            dataframe_from_rows(MIND_LIMITATIONS, ["Brain activity", "Why not"]),
            width="stretch",
            hide_index=True,
        )

    render_mind_camera(
        profile=profile,
        guidance=guidance,
        activity=activity,
        camera_index=profile["camera_index"],
        mirror_mode=profile["mirror_mode"],
        detection_confidence=profile["detection_confidence"],
        presence_confidence=profile["presence_confidence"],
        tracking_confidence=profile["tracking_confidence"],
    )

    with st.expander("Meditation, breathwork, and habit logging", expanded=True):
        render_mind_tab(profile, guidance)


def render_ai_coach(profile: dict[str, Any], guidance: dict[str, str]) -> None:
    section_label("R&Q")
    model = weekly_learning_model(profile, guidance)
    snapshot = recent_training_snapshot(profile, model)

    render_metric_grid(
        [
            ("Dedication", f"{model['avg_dedication']}/100", "This week's average"),
            ("Next target", f"{model['next_week_target']}/100", "Local model target for next week"),
            ("Trend", f"{model['trend_slope']:+.2f}", "Daily dedication slope"),
            ("Logged work", f"{model['total_sets']} sets", f"{model['total_sport']} skill min, {model['total_mind']} mind min"),
        ]
    )

    with st.expander("Data used for personalization", expanded=False):
        st.dataframe(
            dataframe_from_rows(
                [
                    {"Signal": "Readiness", "Value": guidance["readiness"]},
                    {"Signal": "Sleep", "Value": f"{profile['sleep_hours']:.1f} hours"},
                    {"Signal": "Soreness", "Value": f"{profile['soreness']}/10"},
                    {"Signal": "Energy", "Value": f"{profile['energy']}/10"},
                    {"Signal": "Next exercise", "Value": snapshot["next_exercise"]},
                    {"Signal": "Weekly sets", "Value": str(snapshot["weekly_sets"])},
                    {"Signal": "Weekly reps", "Value": str(snapshot["weekly_reps"])},
                    {"Signal": "Skill minutes", "Value": str(snapshot["weekly_sport"])},
                    {"Signal": "Mind minutes", "Value": str(snapshot["weekly_mind"])},
                    {"Signal": "Average RPE", "Value": str(snapshot["avg_rpe"])},
                ],
                ["Signal", "Value"],
            ),
            width="stretch",
            hide_index=True,
        )

    section_label("Weekly learning model")
    suggestions = model["suggestions"]
    for index, suggestion in enumerate(suggestions, start=1):
        st.write(f"{index}. {suggestion}")

    chart_frame = model["frame"].set_index("day")
    chart_cols = st.columns([1, 1])
    with chart_cols[0]:
        st.caption("DEDICATION AND PROGRESS")
        st.line_chart(chart_frame[["dedication_score", "progress_score"]])
    with chart_cols[1]:
        st.caption("TRAINING INPUTS")
        st.bar_chart(chart_frame[["sets", "sport_minutes", "mind_minutes", "habits"]])

    section_label("Ask by text or voice")
    st.session_state.coach_use_internet = True
    c1, c2 = st.columns(2)
    c1.selectbox("Search depth", ["Deep", "Balanced", "Fast"], key="coach_search_depth")
    c2.toggle("Speak replies automatically", key="coach_auto_speak")
    st.caption("Live internet research is always on for R&Q.")

    with st.expander("n8n / Airia automation agent", expanded=False):
        st.toggle("Use automation agent webhooks", key="coach_use_agent_webhooks")
        st.text_input("n8n webhook URL", key="coach_n8n_webhook_url", placeholder="https://your-n8n/webhook/stir-research")
        st.text_input("Airia webhook/API URL", key="coach_airia_webhook_url", placeholder="https://your-airia-agent-endpoint")
        st.text_input("Agent bearer token", key="coach_agent_token", type="password")
        st.caption("STIR sends JSON to these endpoints and expects text or JSON with answer, solution, response, reply, content, output, or result.")

    recorded_question = st.audio_input("Record your question")
    voice_col, hint_col = st.columns([1, 2])
    if voice_col.button("Transcribe recording", width="stretch"):
        transcript, error = transcribe_audio_question(recorded_question)
        if transcript:
            st.session_state.coach_question = transcript
            st.success(f"Transcribed: {transcript}")
        else:
            st.warning(error)
    with hint_col:
        st.caption("Voice transcription uses the browser microphone and an internet speech-recognition request.")

    section_label("AI coach chat")
    if not st.session_state.coach_chat:
        st.session_state.coach_chat = [
            {
                "role": "assistant",
                "content": "Ask any training, athletic, recovery, focus, nutrition, or progress question. R&Q will search the topic, read sources, use your saved data, and give a personalized solution.",
            }
        ]

    for item in st.session_state.coach_chat[-8:]:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.text_area(
        "Ask the AI coach",
        placeholder="Example: My sleep was low and legs are sore. Should I train heavy today?",
        key="coach_question",
        height=95,
    )
    col_send, col_clear = st.columns([1, 1])
    if col_send.button("Send to coach", width="stretch") and question.strip():
        st.session_state.coach_chat.append({"role": "user", "content": question.strip()})
        with st.spinner("Reading your database and researching online..."):
            reply = ai_coach_reply(
                question,
                profile,
                guidance,
                model,
                use_internet=True,
                search_depth=str(st.session_state.coach_search_depth),
            )
        st.session_state.coach_latest_reply_id = int(st.session_state.coach_latest_reply_id) + 1
        st.session_state.coach_chat.append(
            {
                "role": "assistant",
                "content": reply,
                "reply_id": st.session_state.coach_latest_reply_id,
            }
        )
        st.rerun()
    if col_clear.button("Clear chat", width="stretch"):
        st.session_state.coach_chat = []
        st.session_state.coach_spoken_reply_id = 0
        st.rerun()

    last_reply_item = next(
        (item for item in reversed(st.session_state.coach_chat) if item["role"] == "assistant"),
        {"content": "Ask R&Q a question to generate a personalized answer.", "reply_id": 0},
    )
    last_reply = str(last_reply_item.get("content", "Ask R&Q a question to generate a personalized answer."))
    last_reply_id = int(last_reply_item.get("reply_id") or st.session_state.coach_latest_reply_id or 0)
    speak_button(last_reply, "Speak latest coach reply")
    if (
        st.session_state.coach_auto_speak
        and last_reply_id
        and last_reply_id != st.session_state.coach_spoken_reply_id
    ):
        auto_speak(last_reply, last_reply_id)
        st.session_state.coach_spoken_reply_id = last_reply_id


def render_logger(profile: dict[str, Any], guidance: dict[str, str], bmi: float) -> None:
    section_label("Workout log")
    day_keys = list(WORKOUT_PLAN.keys())
    default_index = day_keys.index(profile["active_day"]) if profile["active_day"] in day_keys else 0
    day_key = st.selectbox("Training day", day_keys, index=default_index)
    st.session_state.active_day = day_key

    rows = plan_rows(day_key)
    exercises = [row["Exercise"] for row in rows]
    selected_exercise = st.selectbox("Exercise completed", exercises)
    block = next((row["Block"] for row in rows if row["Exercise"] == selected_exercise), "")

    c1, c2, c3, c4, c5 = st.columns(5)
    sets = c1.number_input("Sets", min_value=0, max_value=20, value=3, step=1)
    reps = c2.number_input("Reps", min_value=0, max_value=500, value=10, step=1)
    weight = c3.number_input("Weight kg", min_value=0.0, max_value=500.0, value=0.0, step=2.5)
    duration = c4.number_input("Minutes", min_value=0, max_value=240, value=0, step=1)
    rpe = c5.slider("RPE", min_value=1, max_value=10, value=7)
    notes = st.text_area("Notes", value="", height=90)

    cols = st.columns([1, 1, 1])
    if cols[0].button("Save set", width="stretch"):
        row = build_log_row(
            profile,
            guidance,
            bmi,
            day_key,
            block,
            selected_exercise,
            sets,
            reps,
            weight,
            duration,
            rpe,
            notes,
            source="Manual",
        )
        insert_log(row)
        st.session_state.logs = fetch_logs()
        st.success("Set saved to local database.")

    if cols[1].button("Save camera reps now", width="stretch"):
        inferred = infer_camera_exercise(selected_exercise)
        row = build_log_row(
            profile,
            guidance,
            bmi,
            day_key,
            block,
            f"{selected_exercise} ({inferred} camera count)",
            sets,
            st.session_state.reps,
            weight,
            duration,
            rpe,
            notes,
            source="Camera analyzer",
            session_id=f"manual-camera-save-{int(time.time())}",
        )
        insert_log(row)
        st.session_state.logs = fetch_logs()
        st.success("Camera reps saved to local database.")

    if cols[2].button("Clear database", width="stretch"):
        delete_all_logs()
        st.session_state.logs = []
        st.success("Local workout database cleared.")

    saved_logs = fetch_logs()
    st.session_state.logs = saved_logs
    history_columns = [
        "timestamp",
        "day",
        "block",
        "exercise",
        "sets",
        "reps",
        "weight_kg",
        "duration_min",
        "rpe",
        "source",
        "suggestion",
    ]
    if saved_logs:
        st.dataframe(
            dataframe_from_rows(saved_logs, history_columns),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download CSV",
            data=create_csv(saved_logs),
            file_name=f"stir_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            width="stretch",
        )
    else:
        st.dataframe(dataframe_from_rows([], history_columns), width="stretch", hide_index=True)
        st.info("No logged sets yet.")


def summarize_set_suggestion(reps: int, sets: int, rpe: int, guidance: dict[str, str]) -> str:
    if rpe >= 9:
        return "High effort. Keep next set lighter or stop if form drops."
    if reps == 0 and sets == 0:
        return "Log warmup, mobility, or recovery work with notes."
    if rpe <= 5:
        return "Effort was easy. Add reps, load, or control next time."
    return f"Good working set. Today: {guidance['intensity']}"


def render_database(profile: dict[str, Any], guidance: dict[str, str], bmi: float) -> None:
    section_label("Local database")
    logs = fetch_logs()
    sports_logs = fetch_table("sports_logs")
    mind_logs = fetch_table("mind_logs")
    habit_logs = fetch_table("habit_logs")
    total_entries = len(logs)
    total_sets = sum(int(row["sets"]) for row in logs)
    total_reps = sum(int(row["reps"]) for row in logs)
    total_volume = sum(float(row["sets"]) * float(row["reps"]) * float(row["weight_kg"]) for row in logs)
    total_sports_minutes = sum(int(row["duration_min"]) for row in sports_logs)
    total_mind_minutes = sum(int(row["duration_min"]) for row in mind_logs)

    section_label("Client profile summary")
    render_metric_grid(
        [
            ("BMI", f"{bmi:.1f}", bmi_label(bmi)),
            ("Readiness", guidance["readiness"], guidance["recovery"]),
            ("Athletic", profile["primary_sport"], SPORT_PROGRAMS[profile["primary_sport"]]["focus"]),
            ("Mind goal", profile["mind_goal"], guidance["priority"]),
        ]
    )

    section_label("Stored performance summary")
    render_metric_grid(
        [
            ("Workout reps", str(total_reps), f"{total_sets} total sets, {total_entries} entries"),
            ("Skill minutes", str(total_sports_minutes), f"{len(sports_logs)} sessions"),
            ("Mind minutes", str(total_mind_minutes), f"{len(mind_logs)} mind sessions"),
            ("Habits", str(len(habit_logs)), f"Stored in {DB_PATH.name}"),
        ]
    )

    day_summary = database_summary("day") if logs else []
    exercise_summary = database_summary("exercise") if logs else []
    sport_rows = sports_summary() if sports_logs else []
    mind_rows = mind_summary() if mind_logs else []
    habit_rows = habit_summary() if habit_logs else []

    left, right = st.columns([1, 1])
    with left:
        section_label("By day")
        st.dataframe(
            dataframe_from_rows(
                day_summary,
                ["name", "entries", "total_sets", "total_reps", "volume_load", "avg_rpe"],
            ),
            width="stretch",
            hide_index=True,
        )
    with right:
        section_label("By exercise")
        st.dataframe(
            dataframe_from_rows(
                exercise_summary,
                ["name", "entries", "total_sets", "total_reps", "volume_load", "avg_rpe"],
            ),
            width="stretch",
            hide_index=True,
        )

    sport_col, mind_col, habit_col = st.columns([1, 1, 1])
    with sport_col:
        section_label("Skill summary")
        st.dataframe(
            dataframe_from_rows(sport_rows, ["sport", "sessions", "total_minutes", "avg_intensity"]).rename(
                columns={"sport": "analyzer", "total_minutes": "total_skill_minutes"}
            ),
            width="stretch",
            hide_index=True,
        )
    with mind_col:
        section_label("Mind summary")
        st.dataframe(
            dataframe_from_rows(
                mind_rows,
                ["session_type", "sessions", "total_minutes", "mood_change", "stress_drop"],
            ),
            width="stretch",
            hide_index=True,
        )
    with habit_col:
        section_label("Habit summary")
        st.dataframe(
            dataframe_from_rows(habit_rows, ["habit", "entries", "done_count"]),
            width="stretch",
            hide_index=True,
        )

    section_label("Saved history")
    history_columns = [
        "id",
        "timestamp",
        "customer",
        "day",
        "block",
        "exercise",
        "sets",
        "reps",
        "weight_kg",
        "duration_min",
        "rpe",
        "bmi",
        "readiness",
        "source",
        "suggestion",
        "notes",
    ]
    st.dataframe(
        dataframe_from_rows(logs, history_columns),
        width="stretch",
        hide_index=True,
    )
    if not logs:
        st.info("No workout records yet. Turn on the Analyzer camera and complete reps, or save a set from Log.")

    section_label("Skill sessions")
    st.dataframe(
        dataframe_from_rows(
            sports_logs,
            ["timestamp", "customer", "sport", "drill", "duration_min", "intensity", "suggestion", "notes"],
        ).rename(columns={"sport": "analyzer", "drill": "ability", "duration_min": "minutes"}),
        width="stretch",
        hide_index=True,
    )

    section_label("Mind sessions")
    st.dataframe(
        dataframe_from_rows(
            mind_logs,
            [
                "timestamp",
                "customer",
                "session_type",
                "protocol",
                "duration_min",
                "mood_before",
                "mood_after",
                "stress_before",
                "stress_after",
                "suggestion",
                "notes",
            ],
        ),
        width="stretch",
        hide_index=True,
    )

    section_label("Habits")
    st.dataframe(
        dataframe_from_rows(habit_logs, ["entry_date", "timestamp", "customer", "habit", "status", "notes"]),
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    set_page_style()
    init_database()
    initialize_state()
    if not st.session_state.authenticated:
        render_auth_page()
        return

    profile = sidebar_profile()

    bmi = calculate_bmi(profile["weight_kg"], profile["height_cm"])
    guidance = build_personalized_guidance(
        bmi=bmi,
        goal=profile["goal"],
        experience=profile["experience"],
        sleep_hours=profile["sleep_hours"],
        soreness=profile["soreness"],
        energy=profile["energy"],
        injury_notes=profile["injury_notes"],
    )

    active_page = render_header(profile["customer_name"])

    if active_page == "Analyzer":
        analyzer_mode = st.radio(
            "Analyzer mode",
            ANALYZER_MODES,
            horizontal=True,
            label_visibility="collapsed",
        )
        if analyzer_mode == "Workout":
            render_workout_analyzer_mode(profile, guidance, bmi)
        elif analyzer_mode == "Mental":
            render_mind_tracker_mode(profile, guidance)
        else:
            render_ai_coach(profile, guidance)

    elif active_page == "Program":
        section_label("Weekly split")
        program_days = list(WORKOUT_PLAN.keys())
        active_program_index = program_days.index(st.session_state.active_day) if st.session_state.active_day in program_days else 0
        selected_day = st.selectbox(
            "Day",
            program_days,
            index=active_program_index,
            key="program_day_select",
        )
        st.session_state.active_day = selected_day
        render_plan(selected_day, profile["customer_name"], int(profile["target_sets"]))

    elif active_page == "Log":
        render_logger(profile, guidance, bmi)

    else:
        render_database(profile, guidance, bmi)


if __name__ == "__main__":
    main()
