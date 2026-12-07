# Reproducibility and Deployment (paper subsection)

**Architecture.** An Angular form (port 4200) collects the 68 model inputs (city plus 67 daily weather, lag and rolling features) and sends them as JSON to a Flask REST API (port 5000, `POST /predict`). Flask loads one fitted scikit-learn pipeline (mean imputer, MinMax scaler, one-hot city, Random Forest) and returns the class and the probability of rain tomorrow (>= 1 mm). In development the Angular proxy forwards `/api/*` to Flask. A "Load sample" dropdown fills the form with a real rain-followed or dry-followed day for the selected South Punjab city.

**Study area and data.** Ten South Punjab cities (Multan, Bahawalpur, Rahim Yar Khan, Dera Ghazi Khan, Muzaffargarh, Khanewal, Vehari, Bahawalnagar, Layyah, Sahiwal), daily ERA5 reanalysis from Open-Meteo, 2000-01-01 to 2025-12-31, built by `backend/build_dataset.py` (36 raw variables, engineered features verified identical to the earlier Islamabad/Karachi dataset). Training years 2000-2018, validation 2019-2021, test 2022-2025 (no shuffling).

**Technologies.** Python 3.12, Flask 3.1.3, scikit-learn 1.8.0, pandas, Angular 21, Node 24, Docker, Docker Compose, Git, GitHub, GitHub Actions.

**Container configuration.** One Dockerfile and `.dockerignore` per service (backend `python:3.12-slim`; frontend `node:24-alpine`). `compose.yaml` defines `backend` and `frontend`, publishes 5000 and 4200, gives the backend a health check, and starts the frontend after it is healthy. Under Compose the frontend proxy targets `http://backend:5000` (`proxy.docker.conf.json`). Virtual environments, `node_modules`, caches and the large generated CSV files stay out of Git and the build contexts; no secrets are used (Open-Meteo needs no key).

**Repository.** <PASTE GITHUB URL> (single root repository, branch main). Commits: <HASH 1>, <HASH 2>.

**CI workflows.** `ci.yml` runs the backend tests (API tests and offline data-builder tests) and builds the Angular app. `docker-build.yml` runs `docker compose build`, starts the backend and checks `GET /health`. `pages.yml` publishes the static interface.

**Verification evidence.** Fig. A local run with the sample dropdown and a prediction; Fig. B `docker compose ps` (hello services Up, 5000/4200); Fig. C GitHub repository; Fig. D green Actions runs.

**Issues and resolutions.** (1) Flask bound to 127.0.0.1 is unreachable from another container: the host is read from `FLASK_HOST` (0.0.0.0 in the image). (2) The proxy target 127.0.0.1 points at the frontend container itself under Compose: a second proxy file targets the `backend` service. (3) `depends_on` alone does not wait for readiness: a health check with `condition: service_healthy` was added. (4) Neighbouring cities lie in the same or adjacent ERA5 cells: the rain-correlation table (`data/rain_correlation_between_cities.csv`) is reported and the cities are not treated as independent. <ADD YOUR OWN>

**Limitations.** A successful workflow shows tests pass, images build and the backend answers `/health` on a clean runner. It is not evidence of forecast accuracy (see test-set metrics in `docs/metrics.json`), production readiness, public deployment or continuous deployment. The containers run the Angular development server and Flask's built-in server. ERA5 is reanalysis, not station observations.
