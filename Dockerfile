# =============================================================================
# RAG Agent — Dockerfile (Using Python + torch CPU)
# =============================================================================
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (torch CPU is smaller than CUDA)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src ./src
COPY main.py .
COPY .env.example .

# Create necessary directories
RUN mkdir -p ./chroma_db ./data ./data/uploads ./.files

# Expose port
EXPOSE 8000

# Default environment variables
ENV CHAINLIT_HOST=0.0.0.0
ENV CHAINLIT_PORT=8000
ENV CHROMA_PERSIST_DIR=/app/chroma_db

# Run the application
CMD ["chainlit", "run", "main.py", "--host", "0.0.0.0", "--port", "8000"]