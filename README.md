# AI Podcast Clipper Backend
LIVE APP: https://podcast-moments.vercel.app/

Backend service for turning long-form podcast videos into short vertical clips. The app runs on Modal with a GPU, downloads a source video from S3, transcribes it, asks Gemini to identify interesting moments, reframes the video around the active speaker, optionally adds subtitles, and uploads the finished clip back to S3.

## Features

- Modal GPU deployment using an NVIDIA CUDA base image.
- WhisperX transcription and alignment for word-level timestamps.
- Sarvam AI fallback for Hindi transcription with transliterated output.
- Gemini-based clip moment detection.
- LR-ASD active speaker detection for speaker-focused vertical crops.
- FFmpeg/OpenCV video processing into 1080x1920 clips.
- ASS subtitle generation for English clips.
- S3 download and upload integration.
- Bearer token protection for the processing endpoint.

## Project Structure

```text
.
|-- main.py              # Modal app, endpoint, transcription, clipping, upload flow
|-- requirements.txt     # Python dependencies used by the Modal image
|-- yt-download.py       # Small helper script for downloading a YouTube video locally
|-- LR-ASD/              # Active speaker detection model/code, required at deploy time
`-- .gitignore
```

## Requirements

- Python 3.12
- Modal account and Modal CLI
- AWS S3 bucket containing input podcast videos
- AWS credentials with permission to read and write the configured bucket
- Gemini API key
- Sarvam API key, required when Hindi audio is detected
- LR-ASD folder available locally before deployment

The Modal image installs FFmpeg, CUDA/PyTorch, OpenCV, WhisperX, and the rest of the Python dependencies during deployment.

## Setup

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install local dependencies:

```powershell
pip install -r requirements.txt
pip install modal requests pytubefix
```

Authenticate with Modal:

```powershell
modal setup
```

Create the Modal secret used by `main.py`. Include all environment variables needed by the app:

```powershell
modal secret create ai-podcast-clipper `
  S3_BUCKET=your-bucket-name `
  AUTH_TOKEN=your-api-token `
  GEMINI_API_KEY=your-gemini-api-key `
  SARVAM_API_KEY=your-sarvam-api-key `
  AWS_ACCESS_KEY_ID=your-aws-access-key `
  AWS_SECRET_ACCESS_KEY=your-aws-secret-key `
  AWS_DEFAULT_REGION=your-aws-region
```

## Deploy

Deploy the Modal app:

```powershell
modal deploy main.py
```

Modal will build the container image, copy the local `LR-ASD` directory into the image, create or attach the model cache volume, and expose the FastAPI endpoint.

## API Usage

The backend exposes one POST endpoint through Modal:

```http
POST /process_video
Authorization: Bearer <AUTH_TOKEN>
Content-Type: application/json
```

Request body:

```json
{
  "s3_key": "folder/input-video.mp4"
}
```

Example request:

```powershell
$headers = @{
  "Authorization" = "Bearer your-api-token"
  "Content-Type" = "application/json"
}

$body = @{
  s3_key = "test1/AjayBanga.mp4"
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri "https://your-modal-endpoint.modal.run" `
  -Headers $headers `
  -Body $body
```

The service writes generated clips back to the same S3 folder as the input video using names like:

```text
folder/clip_0.mp4
```

## Local Test Entrypoint

`main.py` includes a Modal local entrypoint with a sample request:

```powershell
modal run main.py
```

Before using it, update the hard-coded endpoint URL, S3 key, and bearer token near the bottom of `main.py`.

## Processing Flow

1. Validate the bearer token from the `Authorization` header.
2. Download the input video from `S3_BUCKET` using the supplied `s3_key`.
3. Extract audio and transcribe it with WhisperX.
4. Use Sarvam AI for Hindi transcription when Hindi is detected.
5. Send word-level transcript timestamps to Gemini to choose 30-60 second clip moments.
6. For each selected moment, cut the video and extract audio.
7. Run LR-ASD to find active speakers.
8. Create a 1080x1920 vertical crop centered on the active speaker.
9. Add subtitles for English transcripts.
10. Upload the completed clip to S3.

## Notes

- The current endpoint processes only the first identified clip because `clip_moments[:1]` is used in `main.py`.
- Input and output videos are expected to be MP4 files.
- Generated temporary files are stored under `/tmp/<run_id>` inside the Modal container and removed after processing.
- Large local MP4 files, virtual environments, Python caches, `.env`, and `LR-ASD/` are ignored by Git.
