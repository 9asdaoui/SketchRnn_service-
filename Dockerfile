FROM python:3.9-slim

WORKDIR /app


# Install system build dependencies for magenta/numba/llvmlite
RUN apt-get update && \
	apt-get install -y --no-install-recommends build-essential python3-dev llvm && \
	rm -rf /var/lib/apt/lists/*

# Copy requirements and install all dependencies in one go (TensorFlow-only stack)
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt


# Copy models directory
COPY models /app/models


# Copy application and test script
COPY app.py .
COPY download_models.py .
COPY test_app.py .

# Download models at build time
RUN python download_models.py

EXPOSE 5000

CMD ["python", "app.py"]