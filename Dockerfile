FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RECRUIT_DATABASE_PATH=/app/data/recruitment.sqlite3

WORKDIR /app
COPY requirements.lock.txt ./requirements.lock.txt
RUN python -m pip install --no-cache-dir -r requirements.lock.txt
COPY app ./app
COPY data ./data
COPY docs ./docs
COPY README.md ./README.md
RUN mkdir -p /app/data

EXPOSE 5188
HEALTHCHECK --interval=20s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:5188/api/health', timeout=2)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5188"]
