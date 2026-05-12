# Use slim variant to keep image size small (~60% smaller than full python:3.11 image).
# The slim image omits documentation, compilers, and dev headers we don't need at runtime.
FROM python:3.11-slim

WORKDIR /app

# Copy requirements first — Docker caches this layer separately.
# If only source code changes (main.py), this layer is reused and pip
# doesn't reinstall packages. This dramatically speeds up iterative builds.
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the FastAPI application source.
COPY backend/main.py .

# Copy trained model artifacts — these are baked into the image at build time.
# This means the container is fully self-contained: no external model server,
# no volume mount, no network call to fetch the model. The trade-off is that
# retraining the model requires rebuilding the image (handled by CI/CD).
COPY model/artifacts/ model/artifacts/

# Document the port this service listens on.
# This is metadata only — it does NOT publish the port; that's done in docker-compose.
EXPOSE 8000

# Start uvicorn with host 0.0.0.0 so it accepts connections from outside the
# container (Docker's network bridge). Binding to 127.0.0.1 would make the
# service unreachable from the host or other containers.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
