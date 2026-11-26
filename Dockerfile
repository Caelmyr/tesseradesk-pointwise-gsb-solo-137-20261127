FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --only-binary=:all: --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 BIND_ADDRESS=0.0.0.0 TESSERA_DATA=/data OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EXPOSE 8080
CMD ["./start.sh"]
