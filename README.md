# Handwritten Math Equation Solver

Handwritten mathematical equation recognition and solver — a Flask web app that
recognizes handwritten equations (CNN symbol recognizer + layout analysis) and
solves basic, algebraic and calculus problems.

This repository contains the source for the backend, frontend, ML pipeline and
solver modules. Large trained models and datasets are intentionally excluded
from the repository (see `.gitignore`). If you need to run recognition on a
fresh clone, publish your trained model separately (GitHub Release or Git LFS).

## Quick start (Windows, PowerShell)

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Run the web app:

```powershell
.\.venv\Scripts\Activate.ps1
python backend/app.py
# then open http://127.0.0.1:5000 in your browser
```

## Notes
- Keep the repository folder structure intact (`backend/`, `ml/`, `frontend/`, `data/`).
- Do not commit large model checkpoints or datasets. Use Git LFS or Releases for models.
- Update `data/class_mapping.txt` or `data/class_mapping_calculus.txt` if you change the symbol classes.

## Contact
If you need help running the project or want to include trained weights in a release, open an issue on this repository.


