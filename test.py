import pyttsx3
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import ollama
from ollama import chat

engine = pyttsx3.init()
voices = engine.getProperty('voices')
engine.setProperty('rate', 180)
engine.setProperty('voice', voices[0].id)

def speak(text):
    engine.say(text)
    engine.runAndWait()
    engine.stop()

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

SYSTEM_PROMPT = (
    "You are Jarvis AI from Iron Man. "
    "Don't make long responses. "
    "Be polite, call the user 'sir', and respond in English unless told otherwise. "
    "If asked to shut down, simply reply '<quit>'."
)

messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]

def chat_jarvis(user_input):
    messages.append({'role': 'user', 'content': user_input})
    response = chat(model='llama3.2:1b', messages=messages)
    reply = response['message']['content']
    messages.append({'role': 'assistant', 'content': reply})
    return reply

speak(chat_jarvis(voice_input(duration=5, language="en")))