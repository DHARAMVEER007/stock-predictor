# Full-stack image: dashboard (Phase 1-2) + ML deps for later phases
# (sentiment/FinBERT, XGBoost training, backtesting).
FROM python:3.12-slim

WORKDIR /app

# Torch's CPU-only wheel avoids pulling multi-GB CUDA libraries that are
# useless in a container with no GPU.
ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

ENTRYPOINT ["streamlit", "run", "src/dashboard/app.py", \
    "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
