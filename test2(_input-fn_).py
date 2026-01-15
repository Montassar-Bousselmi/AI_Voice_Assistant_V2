import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import torch
model = WhisperModel("small", device="cuda", compute_type="float16")  # use GPU
def voice_input(duration=5, language="en"):
    """
    Records audio from microphone for 'duration' seconds
    and returns the transcribed text using Whisper.
    """
    samplerate = 16000   # Whisper expects 16kHz

    # 🎤 Record audio
    print(f"🎤 Speak now ({duration} seconds)...")
    audio = sd.rec(int(samplerate * duration), samplerate=samplerate,
                   channels=1, dtype='float32')
    sd.wait()  # wait until recording is done

    # 🔄 Flatten to 1D array
    audio = audio.flatten()

    # 🧠 Transcribe
    segments, info = model.transcribe(audio, language=language)

    # 📝 Collect results
    text = " ".join([seg.text for seg in segments])
    return text
print(voice_input(duration=5, language="en"))
