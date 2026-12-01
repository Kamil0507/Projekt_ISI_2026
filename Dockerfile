FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PORT=8000

WORKDIR /app

# zaleznosci osobno, zeby warstwa z pip trafiala do cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# katalogi na artefakty, wyniki i baze (montowane przez compose)
RUN mkdir -p models reports var

EXPOSE 8000

CMD ["python", "app.py"]
