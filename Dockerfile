FROM python:3.10-slim AS builder

WORKDIR /app

# Install build-time system deps
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch (avoids 2GB+ of NVIDIA/CUDA libraries).
# The PyTorch index ships a typing_extensions wheel whose metadata name
# ('typing_extensions') doesn't match the expected 'typing-extensions'. pip
# >=24.1 rejects that and falls back to a source build needing flit_core, which
# isn't on the PyTorch index — breaking the build. Two guards:
#   1. Pin pip to a version that accepts the wheel as-is.
#   2. Pre-install typing_extensions from PyPI so torch finds it satisfied and
#      never fetches the bad wheel (deterministic even if pip changes again).
RUN python -m pip install --no-cache-dir "pip==24.0"
RUN pip install --no-cache-dir "typing_extensions>=4.10.0"
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the Python dependencies
# Install the rest of the Python dependencies
COPY requirements.txt .

RUN python -c "import sys, platform; print(sys.version); print(platform.machine())" \
    && python -m pip install \
       --no-cache-dir \
       --index-url https://pypi.org/simple \
       --default-timeout=300 \
       --retries=10 \
       -r requirements.txt

# Pre-download the Whisper base model into the pip cache location
RUN python -c "import whisper; whisper.load_model('base')"

# Pre-download the rembg model(s) so they are baked into the image and never
# need to reach GitHub at runtime. isnet-general-use is the default (fast on CPU).
# u2netp is also baked as the lightweight in-code fallback.
# For max edge quality: --build-arg REMBG_MODEL=birefnet-general
ARG REMBG_MODEL=isnet-general-use
RUN python -c "from rembg import new_session; new_session('${REMBG_MODEL}'); new_session('u2netp')"


# ── Final image ──────────────────────────────────────────────────────────────
FROM python:3.10-slim

WORKDIR /app

# Runtime system deps only (no git, no build tools)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy Whisper model cache from builder
COPY --from=builder /root/.cache /root/.cache

# Copy rembg model cache from builder (~/.u2net/)
COPY --from=builder /root/.u2net /root/.u2net

# Background-removal model — must match the model baked into the image above.
# isnet-general-use is ~0.4s on CPU. birefnet-general is slower/heavier on CPU.
ARG REMBG_MODEL=isnet-general-use
ENV REMBG_MODEL=${REMBG_MODEL}

# Copy application code
COPY . .

# Start the FastAPI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
