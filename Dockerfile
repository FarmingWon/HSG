FROM python:3.10-slim

WORKDIR /workspace

COPY requirements.txt ./
RUN pip install --no-cache-dir torch==2.4.1+cu118 --index-url https://download.pytorch.org/whl/cu118 \
    && pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 scikit-learn==1.7.2 pyyaml

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY data/ ./data/
COPY tests/ ./tests/
COPY run_all.sh run_train.sh run_inference.sh ./

ENV PYTHONPATH=/workspace/src

ENTRYPOINT ["/bin/bash"]
