## How to deploy and use

1. Install Docker

2. pip install -r requirements.txt

3. python train_segmentation.py

4. docker build -t aerial-segmentation-app .

5. docker run -d -p 5000:5000 --env-file .env --name segmentation-container aerial-segmentation-app

# Test

curl.exe -X POST http://localhost:5000/predict -H "x-api-key: super_secret_dev_key_123" -F "file=@test_image.jpg"