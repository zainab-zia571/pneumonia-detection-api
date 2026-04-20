---
title: Pneumonia Detection API
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Pneumonia Detection API

FastAPI-based API for detecting pneumonia from chest X-ray images.

## API Endpoints

- `GET /health` - Health check
- `POST /predict` - Upload image file for prediction
- `POST /predict-base64` - Send base64 encoded image
