# GitHub Upload Guide

## Recommended Repository Name

`stir-ai-training-platform`

## Files To Upload

Upload everything inside the `stir-github-release` folder:

- `app.py`
- `requirements.txt`
- `README.md`
- `LICENSE`
- `.gitignore`
- `pose_landmarker_lite.task`
- `docs/`
- `assets/`

Do not upload runtime files from the original working folder:

- `stir.db`
- `__pycache__/`
- `streamlit_stdout.log`
- `streamlit_stderr.log`

## Git Commands

```powershell
cd C:\Users\login\Documents\Codex\2026-05-06\file-edit-view-window-help-stir\stir-github-release
git init
git add .
git commit -m "Initial STIR AI training platform"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/stir-ai-training-platform.git
git push -u origin main
```

## Run Locally

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m streamlit run app.py
```

## GitHub README Media

Use these files in the README or project page:

- Demo video: `assets/stir_demo.mp4`
- Architecture image: `assets/architecture.png`
- Demo cover: `assets/demo_cover.png`

## Notes

The app creates `stir.db` automatically when it runs. That file stores private client data, so it is ignored by Git.
