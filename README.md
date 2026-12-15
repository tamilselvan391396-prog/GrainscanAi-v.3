# GrainScan AI backend

This folder contains the FastAPI backend used by the GrainScan AI website.

## Deploy from a phone using GitHub + Render

1. Create a new public GitHub repository named `GrainScanAI-backend`.
2. Extract this ZIP on your phone.
3. Upload `main.py`, `requirements.txt`, and `README.md` to the root of that new repository.
4. In Render, create a **New Web Service** and connect the new repository.
5. Use:
   - Runtime: Python 3
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. After deployment, test `https://YOUR-SERVICE.onrender.com/health` and open `/docs`.

## Connect the website

After you have a real Render URL, edit `config.js` in your existing website repository:

`window.GRAINSCAN_API_BASE = "https://YOUR-SERVICE.onrender.com";`

Keep the quotation marks. Save/commit the change, then reload the website.

## Important limitations

The image score is a simple image-statistics demonstration, not a trained AI model or certified grain grading system. It cannot detect toxins, guarantee food safety, or measure moisture. History is held in memory and resets when the service restarts. Do not rely on it for long-term records or important commercial/food-safety decisions.
