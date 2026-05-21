FROM python:3.10

WORKDIR /app

COPY . .

RUN pip install --upgrade pip
RUN pip install flask pandas numpy scikit-learn joblib mlflow

EXPOSE 5000

CMD ["python", "app.py"]