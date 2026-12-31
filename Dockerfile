FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements.lock .
# CPU build of torch: the default one adds several GB of GPU libraries this app does not use.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
COPY src ./src
# The search models go into the image, at the revisions pinned in the code, so a new container
# starts without downloading anything and never writes to the model cache.
ENV HF_HOME=/opt/models
RUN python -c "import sys; sys.path.insert(0, 'src'); import rag_engine as r; from sentence_transformers import SentenceTransformer; e = r.EMBEDDERS[r.DEFAULT_EMBEDDER]; SentenceTransformer(e['repo'], revision=e['revision']); r.load_reranker()" \
 && chmod -R a+rX /opt/models
COPY main.py .
ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RAG_DATA_DIR=/data RAG_LOG_FILE=
RUN mkdir /data && chown app:app /data
USER 1000
VOLUME /data
EXPOSE 8000
# On a stop, answers that are being written get time to finish.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "110"]
