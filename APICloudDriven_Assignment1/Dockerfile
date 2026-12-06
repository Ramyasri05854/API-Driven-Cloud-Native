FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
ENV PYTHONPATH=/app
ENV APP_ENV=cloud-vm
ENV DEPLOYMENT_ID=aimlczg549-vm-01

EXPOSE 8000 8501