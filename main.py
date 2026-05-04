from copyreg import pickle
from glob import glob
import json
import pickle
import os
import time
from fastapi import Depends, HTTPException, status
import uuid
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from tqdm import tqdm
import modal
import pathlib
import boto3
import whisperx
import subprocess
from pydantic import BaseModel
import ffmpegcv
from google import genai
import shutil
import pysubs2
import numpy as np
import cv2  
 
class ProcessVideoRequest(BaseModel):
    s3_key: str


image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04",
        add_python="3.12"
    )
    .apt_install([
        "ffmpeg", "libgl1-mesa-glx", "wget", "git", "pkg-config",
        "libavformat-dev", "libavcodec-dev", "libavdevice-dev",
        "libavutil-dev", "libavfilter-dev", "libswscale-dev",
        "libswresample-dev", "build-essential", "clang"
    ])
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip install torch==2.2.2 torchaudio==2.2.2 torchvision==0.17.2 "
        "--index-url https://download.pytorch.org/whl/cu121"
    )
    .run_commands("pip install numpy==1.26.4 --only-binary=numpy")
    .pip_install_from_requirements("requirements.txt")
    .run_commands([
        "mkdir -p /usr/share/fonts/truetype/custom",
        "wget -O /usr/share/fonts/truetype/custom/Anton-Regular.ttf https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf",
        "fc-cache -f -v"
    ])
    .add_local_dir("LR-ASD", "/LR-ASD", copy=True)
)


app = modal.App("ai-podcast-clipper", image=image)
volume = modal.Volume.from_name(
    "ai-podcast-clipper-model-cache", create_if_missing=True
)
mount_path = "/root/.cache/torch"

auth_scheme = HTTPBearer()

def create_vertical_video(tracks, scores, pyframes_path, pyavi_path, audio_path, output_path, framerate=25):
    target_width = 1080
    target_height = 1920

    flist = glob(os.path.join(pyframes_path, "*.jpg"))
    flist.sort()

    faces = [[] for _ in range(len(flist))]

    for tidx, track in enumerate(tracks):
        score_array = scores[tidx]
        for fidx, frame in enumerate(track["track"]["frame"].tolist()):
            slice_start = max(fidx - 30, 0)
            slice_end = min(fidx + 30, len(score_array))
            score_slice = score_array[slice_start:slice_end]
            avg_score = float(np.mean(score_slice) if len(score_slice) > 0 else 0)

            faces[frame].append({
                "track": tidx,
                "score": avg_score,
                's': track['proc_track']['s'][fidx],
                'x': track['proc_track']['x'][fidx],
                'y': track['proc_track']['y'][fidx],
            })

    temp_video_path = os.path.join(pyavi_path, "video_only.mp4")
    vout = None

    for fidx, fname in tqdm(enumerate(flist), total=len(flist), desc="Creating vertical video"):
        img = cv2.imread(fname)
        if img is None:
            print(f"Warning: Could not read frame {fname}")
            continue
        
        current_faces = faces[fidx]
        max_score_face = max(current_faces, key=lambda face: face["score"]) if current_faces else None

        if max_score_face and max_score_face["score"] < 0:
            max_score_face = None

        if vout is None:
            vout = ffmpegcv.VideoWriter(file=temp_video_path, codec=None, fps=framerate, resize=(target_width, target_height))
        
        if max_score_face:
            mode = "crop"
        else:
            mode = "resize"
        
        if mode =="resize":
            scale = target_width / img.shape[1]
            resized_height = int(img.shape[0] * scale)
            resized_image = cv2.resize(img, (target_width, resized_height), interpolation=cv2.INTER_AREA)

            scale_for_bg = max(target_width / img.shape[1], target_height / img.shape[0])
            bg_width = int(img.shape[1] * scale_for_bg)
            bg_height = int(img.shape[0] * scale_for_bg)

            blurred_background = cv2.resize(img, (bg_width, bg_height), interpolation=cv2.INTER_AREA)
            blurred_background = cv2.GaussianBlur(blurred_background, (121,121), 0)

            crop_x = (bg_width - target_width) // 2
            crop_y = (bg_height - target_height) // 2
            blurred_background = blurred_background[crop_y:crop_y+target_height, crop_x:crop_x+target_width]

            center_y = (target_height - resized_height) // 2
            blurred_background[center_y:center_y+resized_height, :] = resized_image

            vout.write(blurred_background)
        
        elif mode == "crop":
            scale = target_height / img.shape[0]
            resized_image = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frame_width = resized_image.shape[1]

            center_x = int(max_score_face['x'] * scale if max_score_face else frame_width // 2)
            top_x = max(min(center_x - target_width // 2, frame_width - target_width), 0)

            image_cropped = resized_image[0:target_height, top_x:top_x+target_width]
            vout.write(image_cropped)
        
    if vout:
        vout.release()
    
    ffmpeg_command = (f"ffmpeg -y -i {temp_video_path} -i {audio_path} "
                      f" -c:v h264 -preset fast -crf 23 -c:a aac -b:a 128k "
                      f"{output_path}")
    
    subprocess.run(ffmpeg_command, shell=True, check=True, capture_output=True, text=True)

def create_subtitles_with_ffmpeg(transcript_segments: list, clip_start: float, clip_end: float, clip_video_path: str, output_path: str, max_words: int = 5):
    temp_dir = os.path.dirname(output_path)
    subtitle_path = os.path.join(temp_dir, "temp_subtitles.ass")

    clip_segments = [segment for segment in transcript_segments 
                     if segment.get("start") is not None
                     and segment.get("end") is not None
                     and segment["end"] > clip_start 
                     and segment["start"] < clip_end]

    subtitles = []
    current_words = []
    current_start = None
    current_end = None

    for segment in clip_segments:
        word = segment.get("word", "").strip()
        seg_start = segment.get("start")
        seg_end = segment.get("end")

        if not word or seg_start is None or seg_end is None:
            continue

        start_rel = max(0.0, seg_start - clip_start)
        end_rel = max(0.0, seg_end - clip_start)

        if end_rel <= 0:
            continue
            
        if not current_words:
            current_start = start_rel
            current_end = end_rel
            current_words = [word]
        elif len(current_words) >= max_words:
            subtitles.append((current_start, current_end, " ".join(current_words)))
            current_words = [word]
            current_start = start_rel   
            current_end = end_rel
        else:
            current_words.append(word)
            current_end = end_rel
    

    if current_words:
        subtitles.append((current_start, current_end, " ".join(current_words)))
    
    subs = pysubs2.SSAFile()

    subs.info["WrapStyle"] = "0"    
    subs.info["ScaledBorderAndShadow"] = "yes"  
    subs.info["PlayResX"] = "1080"
    subs.info["PlayResY"] = "1920"
    subs.info["ScriptType"] = "v4.00+"

    style_name = "Default"
    new_style = pysubs2.SSAStyle()
    new_style.fontName = "Anton"
    new_style.fontsize = 80
    new_style.primarycolor = pysubs2.Color(255, 255, 255)
    new_style.outline = 2.0
    new_style.shadow = 2.0
    new_style.shadowcolor = pysubs2.Color(0, 0, 0, 128)
    new_style.alignment = 2
    new_style.marginl = 50
    new_style.marginr = 50
    new_style.marginv = 300
    new_style.spacing = 0.0

    subs.styles[style_name] = new_style

    for i, (start, end, text) in enumerate(subtitles):
        start_time = pysubs2.make_time(s=start)
        end_time = pysubs2.make_time(s=end)
        line = pysubs2.SSAEvent(
                start=start_time, end=end_time, 
                text=r"{\fnAnton}" + text,   # forces Anton for every event, no fallback
                style=style_name)
        subs.events.append(line)

    subs.save(subtitle_path)

    ffmpeg_cmd = (f"ffmpeg -y -i {clip_video_path} -vf \"ass={subtitle_path}\" "
                  f"-c:v h264 -preset fast -crf 23 {output_path}")

    subprocess.run(ffmpeg_cmd, shell=True, check=True)

        

        

def process_clip(base_dir:str, video_path:str, s3_key:str, start_time:float, end_time:float, index:int, transcript_segments:list):
    clip_name = f"clip_{index}"
    s3_key_dir = os.path.dirname(s3_key)
    output_s3_key = f"{s3_key_dir}/{clip_name}.mp4"
    print(f"Output s3 key: {output_s3_key}")

    clip_dir = base_dir / clip_name
    clip_dir.mkdir(parents=True, exist_ok=True)

    clip_segment_path = clip_dir / f"{clip_name}_segment.mp4"       
    vertical_mp4_path = clip_dir / "pyavi" / "video_out_vertical.mp4"
    subtitle_output_path = clip_dir / "pyavi" / "video_with_subtitles.mp4"

    (clip_dir / "pywork").mkdir(exist_ok=True)
    pyframes_path = clip_dir / "pyframes"
    pyavi_path = clip_dir / "pyavi"
    audio_path = clip_dir / "pyavi" / "audio.wav"

    pyframes_path.mkdir(exist_ok=True)
    pyavi_path.mkdir(exist_ok=True)
    
    duration = end_time - start_time
    cut_command = (f"ffmpeg -i {video_path} -ss {start_time} -t {duration} "
                   f"{clip_segment_path}")
    subprocess.run(cut_command, shell=True, check=True, capture_output=True, text=True)

    extract_audio_command = f"ffmpeg -i {clip_segment_path} -vn -acodec pcm_s16le -ar 16000 -ac 1 {audio_path}"
    subprocess.run(extract_audio_command, shell=True, check=True, capture_output=True, text=True)

    shutil.copy(clip_segment_path, base_dir / f"{clip_name}.mp4")

    columbia_command = (f"python Columbia_test.py --videoName {clip_name} "
                        f"--videoFolder {str(base_dir)} "
                        f"--pretrainModel weight/finetuning_TalkSet.model")
    
    columbia_start_time = time.time()   
    subprocess.run(columbia_command, cwd="/LR-ASD", shell=True, check=True, text=True)
    columbia_end_time = time.time()
    print(f"Columbia processing took {columbia_end_time - columbia_start_time:.2f} seconds")

    
    tracks_path = clip_dir / "pywork" / "tracks.pckl"
    scores_path = clip_dir / "pywork" / "scores.pckl"
    if not tracks_path.exists() or not scores_path.exists():
        raise FileNotFoundError("Tracks or scores file not found for clip")
    
    with open(tracks_path, "rb") as f:
        tracks = pickle.load(f)
    
    with open(scores_path, "rb") as f:
        scores = pickle.load(f)

    cvv_start_time = time.time()    
    create_vertical_video(tracks, scores, pyframes_path, pyavi_path, audio_path, vertical_mp4_path)
    cvv_end_time = time.time()
    print(f"Clip {index} -  vertical video creation time {cvv_end_time - cvv_start_time:.2f} seconds") 

    def is_english_only(transcript_segments: list) -> bool:
        """Returns True if transcript contains only English (no Devanagari or other non-Latin scripts)."""
        for segment in transcript_segments:
            word = segment.get("word", "")
            for ch in word:
                if ord(ch) > 127:  # any non-ASCII character = non-English
                    return False
        return True
    
    if is_english_only(transcript_segments):
        print(f"English transcript detected, adding subtitles...")
        create_subtitles_with_ffmpeg(transcript_segments, start_time,
                                 end_time, vertical_mp4_path, subtitle_output_path, max_words=5)
        upload_path = subtitle_output_path
    else:
        print(f"Non-English transcript detected, skipping subtitles...")
        upload_path = vertical_mp4_path

    
    s3_client = boto3.client("s3")
    s3_client.upload_file(str(upload_path), os.environ["S3_BUCKET"], output_s3_key)


@app.cls(gpu="L4", timeout=900, retries=0, secrets=[modal.Secret.from_name("ai-podcast-clipper")], scaledown_window=20, volumes={mount_path: volume})
class AiPodcastClipper:
    @modal.enter()
    def load_model(self):
        print("Loading models...")

        self.whisperx_model = whisperx.load_model(
            "large-v2",
            device="cuda",
            compute_type="float16"
        )
        self.align_models = {}

        print("Transcription models loaded...")

        print("Creating Gemini client...")
        self.gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

        
        print("Gemini client created.")
        
    def fill_missing_timestamps(self, words: list) -> list:
        for i, word in enumerate(words):
            if "start" not in word or "end" not in word:
                prev = next((words[j] for j in range(i - 1, -1, -1) if "start" in words[j]), None)
                nxt = next((words[j] for j in range(i + 1, len(words)) if "start" in words[j]), None)

                if prev and nxt:
                    gap = nxt["start"] - prev["end"]
                    step = gap / (len([w for w in words[words.index(prev):words.index(nxt)] if "start" not in w]) + 1)
                    word["start"] = round(prev["end"] + step, 3)
                    word["end"] = round(word["start"] + step, 3)
                elif prev:
                    word["start"] = round(prev["end"], 3)
                    word["end"] = round(prev["end"] + 0.3, 3)
                elif nxt:
                    word["start"] = round(nxt["start"] - 0.3, 3)
                    word["end"] = round(nxt["start"], 3)
        return words
    
    def transcribe_with_sarvam(self, audio_path: str) -> str:
        import requests as http_requests
        import re

        CHUNK_DURATION_SEC = 29
        SAMPLE_RATE = 16000

        probe_result = subprocess.run(
            f"ffprobe -v error -show_entries format=duration "
            f"-of default=noprint_wrappers=1:nokey=1 {audio_path}",
            shell=True, capture_output=True, text=True
        )
        total_duration = float(probe_result.stdout.strip())

        all_words = []
        offset = 0.0
        chunk_index = 0

        while offset < total_duration:
            chunk_path = str(audio_path).replace(".wav", f"_sarvam_{chunk_index}.wav")
            chunk_actual_duration = min(CHUNK_DURATION_SEC, total_duration - offset)

            subprocess.run(
                f"ffmpeg -y -i {audio_path} -ss {offset} -t {chunk_actual_duration} "
                f"-acodec pcm_s16le -ar {SAMPLE_RATE} -ac 1 {chunk_path}",
                shell=True, check=True, capture_output=True
            )

            with open(chunk_path, "rb") as f:
                response = http_requests.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers={"api-subscription-key": os.environ["SARVAM_API_KEY"]},
                    data={
                        "model": "saaras:v3",
                        "language_code": "hi-IN",
                        "mode": "translit",
                        "with_timestamps": "true",
                    },
                    files={"file": (os.path.basename(chunk_path), f, "audio/wav")},
                    timeout=60,
                )

            os.remove(chunk_path)
            response.raise_for_status()
            data = response.json()

            transcript_text = data.get("transcript", "")
            timestamps = data.get("timestamps", {})

            # Sarvam gives one block per chunk, not per word — interpolate evenly
            chunk_start = timestamps.get("start_time_seconds", [0.0])[0]
            chunk_end   = timestamps.get("end_time_seconds",   [chunk_actual_duration])[0]

            words = [w for w in transcript_text.split() if w]
            n = len(words)
            if n > 0 and (chunk_end - chunk_start) > 0:
                duration_per_word = (chunk_end - chunk_start) / n
                for i, word in enumerate(words):
                    w_start = round(offset + chunk_start + i * duration_per_word, 3)
                    w_end   = round(w_start + duration_per_word, 3)
                    clean_word = re.sub(r'[^\w\s]', '', word).strip()
                    if clean_word:
                        all_words.append({"word": clean_word, "start": w_start, "end": w_end})

            offset = round(offset + chunk_actual_duration, 3)
            chunk_index += 1

        return json.dumps(all_words, ensure_ascii=False)

    def transcribe_video(self, base_dir: str, video_path:str) -> str:
        audio_path = base_dir / "audio.wav"
        extract_cmd = f"ffmpeg -i {video_path} -vn -acodec pcm_s16le -ar 16000 -ac 1 {audio_path}"
        subprocess.run(extract_cmd, shell=True,
                       check=True, capture_output=True)

        print("Starting transcription with WhisperX...")
        start_time = time.time()

        audio = whisperx.load_audio(str(audio_path))
        result = self.whisperx_model.transcribe(audio, batch_size=16)
        detected_language = result["language"]
        print(f"Detected language: {detected_language}")

        SARVAM_LANGUAGES = {"hi", "hi-IN"}   # extend if you add more Indic langs later
        if detected_language in SARVAM_LANGUAGES:
            print("Hindi detected — re-transcribing with Sarvam AI (transliterated)...")
            return self.transcribe_with_sarvam(audio_path)

        if detected_language not in self.align_models:  
            print(f"Loading alignment model for language: {detected_language}")
            self.align_models[detected_language] = whisperx.load_align_model(
                detected_language, device="cuda"
            )

        alignment_model, metadata = self.align_models[detected_language]

        result = whisperx.align(
            result["segments"],
            alignment_model,
            metadata,
            audio,
            device="cuda",
            return_char_alignments=False
        )

        duration = time.time() - start_time
        print("Transcription and alignment took " + str(duration) + " seconds")

        words = result.get("word_segments", [])
        words = self.fill_missing_timestamps(words)
        segments = []

        if "word_segments" in result:
            for word_segment in result["word_segments"]:
                segments.append({
                    "start": word_segment["start"],
                    "end": word_segment["end"],
                    "word": word_segment["word"],
                })

        return json.dumps(segments, ensure_ascii=False)
    
    def identify_moments(self, transcript: dict):
        max_retries = 5
        base_delay = 5

        for attempt in range(max_retries):
            try:
                response = self.gemini_client.models.generate_content(model="gemini-3-flash-preview", contents=f"""
                You are a podcast clip extractor. You will be given a transcript with word-level timestamps.

                CRITICAL RULES - YOU MUST FOLLOW THESE EXACTLY:
                1. Every single clip MUST be between 30 and 60 seconds long. NO EXCEPTIONS.
                2. Calculate duration as: end_timestamp - start_timestamp. This MUST be >= 30.
                3. If a question-answer exchange is too short, extend it by including surrounding context until it reaches 30 seconds.
                4. NEVER output a clip shorter than 30 seconds. If you cannot find clips that are 30-60 seconds, return [].
                5. Clips must not overlap.
                6. Only use timestamps that exist verbatim in the transcript.
                7. Output ONLY a JSON array: [{{"start": float, "end": float}}, ...]. No markdown, no explanation.

                Your task: Find question-and-answer exchanges or compelling stories. Extend each clip with surrounding context to reach 30-60 seconds.

                Avoid: greetings, goodbyes, thank-yous, small talk. Focus on content that would be engaging as a standalone clip.

                The transcript is as follows:\n\n""" + json.dumps(transcript))
                result = response.text

                if not result:
                    print(f"Gemini returned empty response")
                    print(f"Finish reason: {response.candidates[0].finish_reason if response.candidates else 'unknown'}")

                print(f"Identified moments response: {result}")
                return result

            except Exception as e:
                is_503 = (
                    hasattr(e, 'status_code') and e.status_code == 503
                ) or "503" in str(e) or "UNAVAILABLE" in str(e)

                if is_503 and attempt < max_retries - 1:
                    wait = base_delay * (2 ** attempt)  # 5, 10, 20, 40s
                    print(f"Gemini 503 UNAVAILABLE, retrying in {wait}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait)
                else:
                    print(f"Gemini error on attempt {attempt + 1}: {e}")
                    raise
           

    @modal.fastapi_endpoint(method="POST")
    def process_video(self, request: ProcessVideoRequest, token: HTTPAuthorizationCredentials = Depends(auth_scheme)):
        s3_key = request.s3_key

        if token.credentials != os.environ["AUTH_TOKEN"]:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, 
                                detail="Incorrect Bearer Token", 
                                headers= {"WWW-Authenticate": "Bearer"})
        
        run_id = str(uuid.uuid4())
        base_dir = pathlib.Path(f"/tmp/{run_id}")
        base_dir.mkdir(parents=True, exist_ok=True)

        #Download video from S3
        video_path = base_dir / "input.mp4"
        bucket_name = os.environ["S3_BUCKET"]
        s3_client = boto3.client("s3")
        s3_client.download_file(bucket_name, s3_key, str(video_path))

        #Transcribe video and get segments
        transcript_segments_json = self.transcribe_video(base_dir, video_path)
        transcript_segments = json.loads(transcript_segments_json)

        #Identify moments for clips
        print("Identifying moments for clips...")
        identified_moments_raw = self.identify_moments(transcript_segments)

        cleaned_json_str = identified_moments_raw.strip()
        if cleaned_json_str.startswith("```json"):
            cleaned_json_str = cleaned_json_str[len("```json"):].strip()
        if cleaned_json_str.endswith("```"):
            cleaned_json_str = cleaned_json_str[:-len("```")].strip()

        clip_moments = json.loads(cleaned_json_str)
        if not clip_moments or not isinstance(clip_moments, list):
            clip_moments = []
            
        print(clip_moments)
        
        #Process clips
        for index, moment in enumerate(clip_moments[:1]):
            if "start" in moment and "end" in moment:
                print("Processing clip" + str(index) + " from " +
                      str(moment["start"]) + " to " + str(moment["end"]))
                process_clip(base_dir, video_path, s3_key,
                             moment["start"], moment["end"], index, transcript_segments)

        if base_dir.exists():
            print(f"Cleaning up temp dir after {base_dir}")
            shutil.rmtree(base_dir, ignore_errors=True)


@app.local_entrypoint()
def main():
    import requests
    
    url = "https://ayaanniaz--ai-podcast-clipper-aipodcastclipper-proce-4e2caf-dev.modal.run" 

    payload =  {"s3_key": "test1/AjayBanga.mp4"}

    headers = {"content-type": "application/json"
               ,"Authorization": "Bearer 123123"}
    
    response = requests.post(url, json=payload, headers=headers)

    response.raise_for_status() 
    result = response.json()
    print(result)
  