FROM python:3.12-slim

WORKDIR /app

# scipy/scikit-learn wheels cover most needs, but keep build tools available
# in case Railway's build platform resolves to a source build for any dep.
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# data/ and logs/ are where the live runner writes the SQLite model
# registry/trade history and the JSONL decision log -- mount a Railway
# volume at /app/data (and /app/logs if you want logs to survive restarts
# too) or these reset on every redeploy. See railway.json / README for the
# volume mount instructions.
RUN mkdir -p data logs

ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "app.live_runner"]
