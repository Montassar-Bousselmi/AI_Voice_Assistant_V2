
import pyttsx3
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import ollama
from ollama import chat
import tkinter as tk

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


def on_button1_click():
    input_value = entry.get("1.0", tk.END).strip()
    result = chat_jarvis(voice_input(duration=5, language="en"))
    output_area.insert(tk.END, result + "\n")
    speak(result)

def on_button2_click():
    input_value = entry.get("1.0", tk.END).strip()
    result = chat_jarvis(input_value)
    output_area.insert(tk.END, result + "\n")
    speak(result)

# Create the main window
root = tk.Tk()
root.title("Two Button GUI")
root.geometry("480x480")  # Set window size

# Input field (Text widget for larger input area)
entry = tk.Text(root, width=40, height=5, font=("Arial", 12))
entry.pack(pady=20)

# Button 1
button1 = tk.Button(root, text="voice", command=on_button1_click, width=20, height=2)
button1.pack(pady=10)

# Button 2
button2 = tk.Button(root, text="use text input", command=on_button2_click, width=20, height=2)
button2.pack(pady=10)


output_area = tk.Text(root, width=40, height=10, font=("Arial", 12), bg="#f0f0f0")
output_area.pack(pady=10)


# Run the application
root.mainloop()










































x= """import tkinter as tk

def function1(input_value):
    print(f"Function 1 called with input: {input_value}")

def function2(input_value):
    print(f"Function 2 called with input: {input_value}")

def on_button1_click():
    input_value = entry.get("1.0", tk.END).strip()
    function1(input_value)

def on_button2_click():
    input_value = entry.get("1.0", tk.END).strip()
    function2(input_value)

# Create the main window
root = tk.Tk()
root.title("Two Button GUI")
root.geometry("480x480")  # Set window size

# Input field (Text widget for larger input area)
entry = tk.Text(root, width=40, height=5, font=("Arial", 12))
entry.pack(pady=20)

# Button 1
button1 = tk.Button(root, text="Call Function 1", command=on_button1_click, width=20, height=2)
button1.pack(pady=10)

# Button 2
button2 = tk.Button(root, text="Call Function 2", command=on_button2_click, width=20, height=2)
button2.pack(pady=10)

# Run the application
root.mainloop()"""