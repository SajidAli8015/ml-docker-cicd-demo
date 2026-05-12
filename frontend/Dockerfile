# Use slim variant to keep image size small (~60% smaller than full python:3.11 image).
FROM python:3.11-slim

WORKDIR /app

# Copy requirements first — Docker caches this layer separately.
# Changing app.py won't invalidate the pip install layer, so iterative
# builds only re-run pip when requirements.txt actually changes.
COPY frontend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the Streamlit application source.
# The frontend has no ML artifacts — it communicates with the backend via HTTP.
COPY frontend/app.py .

# Document the port Streamlit listens on.
EXPOSE 8501

# Run Streamlit on 0.0.0.0 so it's reachable from outside the container.
# --server.headless=true disables the "Welcome to Streamlit" browser-open prompt,
# which would fail in a headless container environment.
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
