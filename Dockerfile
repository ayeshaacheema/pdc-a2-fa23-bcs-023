FROM python:3.11-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1

# CPU-only PyTorch keeps the image small (no CUDA needed for serving)
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY app/ app/
# model.pt and metrics.json come from the Kaggle training run
COPY model.pt metrics.json ./

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
