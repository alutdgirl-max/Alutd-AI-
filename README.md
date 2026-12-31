# ALUTD AI Fashion & Video API

A comprehensive AI-powered platform for fashion recommendations and video generation using OpenAI and cloud storage.

## 🚀 Features

- **Fashion Chat**: AI-powered fashion recommendations with product suggestions
- **Video Generation**: Create marketing videos from product images
- **Multi-Provider Support**: Sora (OpenAI) video generation
- **Cloud Storage**: Automatic S3 upload for scalable video delivery
- **Interactive API Docs**: Built-in Swagger UI documentation

## 📚 API Documentation

When running the server, access the interactive API documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI JSON**: `http://localhost:8000/openapi.json`

## 🛠️ Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure environment variables in `.env`:
   ```env
   OPENAI_API_KEY=your_openai_key
   AWS_ACCESS_KEY_ID=your_aws_key
   AWS_SECRET_ACCESS_KEY=your_aws_secret
   AWS_REGION=us-east-1
   AWS_S3_BUCKET=your-bucket-name
   ```

3. Run the server:
   ```bash
   uvicorn main:app --reload
   ```

## 📡 API Endpoints

### Chat
- `POST /chat` - Get fashion recommendations

### Video Generation
- `POST /videoapi` - Generate video using Sora (OpenAI) with S3 upload

### Image Processing
- `POST /identify-brand` - Identify the clothing brand from an uploaded image
- `POST /remove-bg` - Remove background from an uploaded image

### Text Processing
- `POST /enhance-description` - Enhance a product description, optionally using an image

### General
- `GET /` - Web interface
- `GET /docs` - API documentation
- `GET /redoc` - Alternative API documentation

## 🔧 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | Yes | OpenAI API key for chat and Sora |
| `AWS_ACCESS_KEY_ID` | No | AWS access key for S3 upload |
| `AWS_SECRET_ACCESS_KEY` | No | AWS secret key for S3 upload |
| `AWS_REGION` | No | AWS region (e.g., us-east-1) |
| `AWS_S3_BUCKET` | No | S3 bucket name for video storage |

## 📝 Usage Examples

### Chat API
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "I need outfit ideas for a wedding"}'
```

### Video Generation (Sora)
```bash
curl -X POST "http://localhost:8000/videoapi" \
  -F "images=@product.jpg" \
  -F "prompt=Create a stunning product showcase video"
```

### Background Removal
```bash
curl -X POST "http://localhost:8000/remove-bg" \
  -F "image=@product.jpg"
```

## 🏗️ Architecture

- **FastAPI**: High-performance async web framework
- **OpenAI**: Chat completions and Sora video generation
- **AWS S3**: Cloud storage for generated videos
- **Pydantic**: Data validation and serialization