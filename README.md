# Rain Tomorrow Predictor — South Punjab (Lab 13 version)
ERA5 weather (Open-Meteo) → Random Forest → Flask REST API → Angular form → Docker Compose → GitHub Actions CI

Same project, same UI and same 68-feature model as the Islamabad/Karachi version, now for **South Punjab**:
Multan, Bahawalpur, Rahim Yar Khan, Dera Ghazi Khan, Muzaffargarh, Khanewal, Vehari, Bahawalnagar, Layyah, Sahiwal.
The only UI change: the two "Load sample" buttons became one **Load sample** dropdown (rain-followed and dry-followed sample for every city).

## 1. Problem
Binary classification: will it rain **tomorrow** (>= 1 mm) in the selected South Punjab city, from today's daily weather,
3 lag days and rolling rain/humidity/pressure features. Target `rain_next_day`; the four "tomorrow" columns are never inputs.

## 2. One-time setup and data (Windows PowerShell, Python 3.12, Node 22+, Docker Desktop)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt

python backend\build_dataset.py      # downloads ERA5 for the 10 cities (~10-20 min) -> data\raw_daily.csv, data\model_ready.csv
python backend\train_model.py        # trains model, writes model bundle, samples, backend\feature_schema.json, frontend\src\app\feature-schema.ts
python backend\make_payload.py       # backend\test_payload.json for the API tests
python -m pytest -q backend\tests

cd frontend
npm install
cd ..
```

## 3. Run locally (2 terminals)
```powershell
# Terminal 1
.\.venv\Scripts\Activate.ps1 ; python backend\app.py
# Terminal 2
cd frontend ; ng serve --open --proxy-config proxy.conf.json
```
Open http://localhost:4200 → **Load sample** dropdown → pick a city sample → **Run local prediction**.

## 4. Docker / Docker Compose
```powershell
docker compose up --build -d
docker compose ps
# open http://localhost:4200, same steps as above
docker compose down
```
`backend/Dockerfile` (python:3.12-slim, Flask on 0.0.0.0:5000 via `FLASK_HOST`), `frontend/Dockerfile` (node:24-alpine, Angular dev server),
`compose.yaml` (backend health check; frontend waits for it). Inside Compose, `frontend/proxy.docker.conf.json` forwards `/api` to the `backend` service.

## 5. API
- `GET /health` → `{status, features, task}`
- `POST /predict` (JSON with all 68 features) → `{prediction, label, rain_probability, probabilities, task, disclaimer}`; 400 on missing/extra fields or bad JSON.

## 6. CI
- `.github/workflows/ci.yml`: backend pytest (incl. offline data-builder tests) + Angular build.
- `.github/workflows/docker-build.yml`: builds both images and smoke-tests `GET /health` on every push/PR.
- `.github/workflows/pages.yml`: static Angular demo on GitHub Pages (predictions disabled there).

## 7. Limitations
Teaching prototype, not an official forecast. ERA5 is modelled reanalysis (not rain-gauge data) on a ~25 km grid, so neighbouring cities
(e.g. Multan / Muzaffargarh / Khanewal) can have very similar weather; see `data\rain_correlation_between_cities.csv`.
A green CI run proves tests pass and images build, not forecast skill or public deployment.
