FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
# torch versi CPU agar image jauh lebih kecil
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY features.yaml ./
ENV HF_HOME=/srv/data/hf
RUN useradd -m svc && mkdir data && chown svc data
USER svc
EXPOSE 8000
# 1 worker: Qdrant embedded hanya boleh dibuka satu proses
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
