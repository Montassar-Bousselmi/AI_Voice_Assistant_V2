import ollama
from ollama import chat

SYSTEM_PROMPT = (
    "You are Jarvis AI from Iron Man. "
    "Be polite, call the user 'sir', and respond in English unless told otherwise. "
    "If asked to shut down, simply reply '<quit>'."
)

messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]

def chat_jarvis(user_input):
    messages.append({'role': 'user', 'content': user_input})
    response = chat(model='artifish/llama3.2-uncensored', messages=messages)
    reply = response['message']['content']
    messages.append({'role': 'assistant', 'content': reply})
    return reply

