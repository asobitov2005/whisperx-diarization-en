# WhisperX Transcription & Diarization for Low VRAM (4GB) GPUs

This project provides a robust Python script to perform fast automatic speech recognition (ASR), word-level timestamp alignment, and speaker diarization using [WhisperX](https://github.com/m-bain/whisperX). 

It is specifically **optimized for GPUs with low VRAM (e.g., NVIDIA GTX 1650 4GB)**. It achieves this by utilizing `int8` quantization via the `faster-whisper` backend and aggressively clearing the GPU VRAM cache (`torch.cuda.empty_cache()`) between the distinct stages of transcription, alignment, and diarization.

## Features
- **Low VRAM Usage**: Runs comfortably on 4GB VRAM.
- **Batched Transcription**: Uses `faster-whisper` with `int8` compute type.
- **Word-Level Timestamps**: Aligns transcriptions to exact timeframes.
- **Speaker Diarization**: Identifies *who* spoke *when* using `pyannote.audio`.
- **Structured Output**: Saves the final timeline automatically into a clean, easy-to-read JSON file matching the audio filename.

---

## Prerequisites (Windows)

1. **Python 3.8 to 3.10** (Recommended)
2. **NVIDIA GPU** with at least 4GB of VRAM.
3. **FFmpeg** installed on your system.
4. **Hugging Face Account** (Required for the Speaker Diarization model).

---

## Installation Guide (Windows)

### 1. Install FFmpeg
Whisper and Pyannote require FFmpeg to read and cut audio files.
Open **PowerShell** as Administrator and run:
```powershell
winget install "FFmpeg (Essentials Build)"
```
*(Note: Close and reopen your terminal after installation so the `ffmpeg` command is recognized in your system path).*

### 2. Install PyTorch with CUDA Support
It is crucial to install the CUDA-enabled version of PyTorch. In your terminal or command prompt, run:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```
*(If you have CUDA 12.1 installed, replace `cu118` with `cu121`).*

### 3. Install Requirements
Install the basic dependencies required by the script:
```bash
pip install -r requirements.txt
```

### 4. Install WhisperX
WhisperX should be installed directly from its official GitHub repository to get the latest features (including the `faster-whisper` backend):
```bash
pip install git+https://github.com/m-bain/whisperX.git
```

---

## Hugging Face Setup (Crucial for Diarization)

To separate speakers (Diarization), the script downloads models from Hugging Face. You must agree to their terms and create an access token.

1. Go to [Hugging Face](https://huggingface.co/) and create an account / log in.
2. Go to the [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) repository and click **"Agree and access repository"**.
3. Go to the [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) repository and do the same.
4. Go to your **[Hugging Face Settings -> Access Tokens](https://huggingface.co/settings/tokens)**.
5. Create a new token with **Read** permissions and copy it. You will paste this into the console when you run the script.

---

## Usage

1. Place your audio files (`.mp3`, `.wav`, `.m4a`, etc.) into a specific folder (e.g., `C:\inputs`).
2. Run the script:
   ```bash
   python transcribe.py
   ```
3. The script will prompt you for:
   - The **input folder** path containing your audio files.
   - The **output folder** path where the JSON results will be saved.
   - Your **Hugging Face Access Token**.

### How it works under the hood
To prevent `Out Of Memory (OOM)` errors on a 4GB GPU, the script processes files in three distinct steps, clearing the VRAM between each:
1. **Transcription**: Loads `medium.en` in `int8` -> Transcribes -> Unloads model -> Clears VRAM.
2. **Alignment**: Loads alignment model -> Aligns timestamps -> Unloads model -> Clears VRAM.
3. **Diarization**: Loads Pyannote pipeline -> Assigns speakers -> Unloads model -> Clears VRAM.

## Output JSON Format
For an audio file named `meeting.mp3`, the script will create `meeting.json` in your output folder looking like this:
```json
{
    "file_name": "meeting.mp3",
    "language": "en",
    "total_speakers": 2,
    "segments": [
        {
            "speaker": "SPEAKER_00",
            "start": 1.25,
            "end": 4.56,
            "text": "Hello, welcome to the project meeting.",
            "words": [
                {"word": "Hello,", "start": 1.25, "end": 1.6},
                {"word": "welcome", "start": 1.65, "end": 2.0}
            ]
        }
    ]
}
```
