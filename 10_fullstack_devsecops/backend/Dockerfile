FROM python:3.12-slim-bookworm
ARG TORCH_INDEX=cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /srv/10_fullstack_devsecops
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY 10_fullstack_devsecops/backend/requirements*.txt backend/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/${TORCH_INDEX} torch==2.2.2 torchvision==0.17.2 && \
    pip install --no-cache-dir -r backend/requirements.txt -r backend/requirements-model.txt && pip check
COPY 04_frame_extraction /srv/04_frame_extraction
COPY 05_face_extraction /srv/05_face_extraction
COPY 06_dataset_dataloader /srv/06_dataset_dataloader
COPY 07_baseline_cnn /srv/07_baseline_cnn
COPY 08_efficientnet_b0 /srv/08_efficientnet_b0
COPY 09_final_evaluation /srv/09_final_evaluation
COPY 10_fullstack_devsecops/backend/*.py backend/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=5s --start-period=80s CMD ["python","-c","import http.client as h; c=h.HTTPConnection('127.0.0.1',8000,timeout=3); c.request('GET','/ready'); assert c.getresponse().status==200"]
CMD ["uvicorn","backend.main:app","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log","--no-proxy-headers"]
