# Dockerfile for the FastAPI inference service
FROM python:3.11-slim

# Create working directory
WORKDIR /app

# Install system dependencies (minimal, kept lean for runtime images)
ENV MPLBACKEND=Agg
RUN pip install --no-cache-dir --upgrade pip

# Copy project files
COPY . /app

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose API port
EXPOSE 5000

# Run FastAPI app
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "5000"]
