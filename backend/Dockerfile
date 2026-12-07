FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 FLASK_HOST=0.0.0.0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py feature_schema.json ./
COPY models ./models
EXPOSE 5000
CMD ["python", "app.py"]
