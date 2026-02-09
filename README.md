# UQAC – Winter 2026 – 8INF883 & 8INF887

This repository contains practical work for:
- 8INF883 – Vision artificielle et traitement d’images
- 8INF887 – Apprentissage profond

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Jupyter kernel (optional)

```bash
python -m ipykernel install --user --name uqac-W26 --display-name "UQAC W26 (.venv)"
```

## Structure

- course_materials/: My lectures support per course
- notebooks/: labs and experiments per course
- src/: reusable Python modules
- data/: local datasets (not tracked)

## Keep the environment reproducible during the semester
Whenever you install something new:
```bash
pip freeze > requirements.txt
git add requirements.txt
git commit -m "Update requirements for lab X"
git push
```

## One tiny note about `.python-version`

✅ Tracked for the repo to “auto-select” Python via pyenv when you cd into the folder (very convenient).
So: keep it committed.