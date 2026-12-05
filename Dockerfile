
FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir pandas numpy scikit-learn joblib fastapi uvicorn

COPY app.py .
COPY models/best_model.pkl models/best_model.pkl

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
