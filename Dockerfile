FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
# main.py reads $PORT (default 8000) and runs uvicorn with one worker: all session state lives in memory.
CMD ["python", "main.py"]
