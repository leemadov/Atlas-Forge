FROM python:3.12-slim
WORKDIR /opt/forge
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY *.py ./
ENV ATLAS_RESTRICTED=1 PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
ENTRYPOINT ["python","atlas_cli.py"]
