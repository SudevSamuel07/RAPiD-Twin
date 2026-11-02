# Dependency Audit : Provisional

A static import scan across source files and notebook code found these third-party import candidates (module names, not a validated install manifest): `PIL`, `albumentations`, `cv2`, `einops`, `fitbit`, `garminconnect`, `google`, `google_auth_oauthlib`, `googleapiclient`, `matplotlib`, `networkx`, `numpy`, `packaging`, `pandas`, `pydantic`, `redis`, `requests`, `scipy`, `skimage`, `sklearn`, `timm`, `torch`, `tqdm`, `ucimlrepo`, `urllib3`, and `vitaldb`.

The Phase 10 notebook also embeds a requirements template with FastAPI, Uvicorn, Celery, Redis, python-multipart, httpx, prometheus-client, Pydantic, PyTorch, NumPy, OpenCV-headless, scikit-learn, Albumentations, timm, NetworkX, SciPy, and scikit-image minimum versions. This is a notebook string, not a generated or validated requirements file.

Do not turn the union of these names into a single mandatory installation set. Separate core research dependencies from API/deployment infrastructure, wearable-provider clients, and optional dataset acquisition packages. The audited environment did not have several optional packages installed, including Redis, Celery, timm, Albumentations, OpenCV, VitalDB, and wearable-provider clients. Environment package versions do not establish project-wide compatibility.

No authoritative root `requirements.txt`, `pyproject.toml`, or working container build manifest was found in the audited workspace. A clean-environment install and import test remains pending; no dependency pins should be invented.
