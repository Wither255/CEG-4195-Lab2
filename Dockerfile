FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for OpenCV/Pillow if needed
RUN apt-get update && apt-get install -y libglib2.0-0 libsm6 libxext6 libxrender-dev && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# We expose 5000 for Flask
EXPOSE 5000

CMD ["python", "app.py"]