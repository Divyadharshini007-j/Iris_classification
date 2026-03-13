# ML Project Setup with MLflow and Docker

This boilerplate project features model training, tracking metrics with MLflow, serving predictions via a FastAPI application, and containerization using Docker for seamless deployment (e.g., on Railway).

## Local Development

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model:**
   ```bash
   python train.py
   ```
   This will train the model, log it to MLflow (creates an `mlruns` directory), and save a `model.joblib` file natively.

3. **View MLflow Tracking UI (Optional):**
   ```bash
   mlflow ui
   ```
   Navigate to `http://127.0.0.1:5000` to interact with your model experiments.

4. **Run the API locally:**
   ```bash
   uvicorn app:app --reload
   ```
   The API will start at `http://127.0.0.1:8000`. You can visit `http://127.0.0.1:8000/docs` to test the `/predict` endpoint interactively.

## Deployment on Railway

Railway simplifies app deployment, particularly when you use Docker.

1. Init a Git repository and commit your code.
2. Link the repository to your Railway account, or deploy from the CLI.
3. Railway automatically detects the `Dockerfile` and builds your application image.
4. Set up deployment settings or environment variables on Railway if needed. The Dockerfile exposes the standard `PORT` environment variable which Railway injects automatically.
