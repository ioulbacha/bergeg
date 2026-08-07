# Use an official Python runtime with slim footprint
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install basic networking utilities for checking backend status if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install packages
COPY requirements.txt /app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the Streamlit application
COPY . /app/

# Expose Streamlit's default port
EXPOSE 8501

# Add a healthcheck to ensure the container is running optimally
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1