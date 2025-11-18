from groq import Groq
from json import load, dump
import datetime
from dotenv import dotenv_values
import os  # Needed for cross-platform file paths

# Load environment variables
env_vars = dotenv_values(".env")
Username = env_vars.get("Username")
Assistantname = env_vars.get("Assistantname")
GroqAPIKey = env_vars.get("GroqAPIKey")

# Initialize Groq client
client = Groq(api_key=GroqAPIKey)

# Define system message and real-time information
def RealtimeInformation():
    now = datetime.datetime.now()
    return (
        f"Please use this real-time information if needed,\n"
        f"Day: {now.strftime('%A')}\n"
        f"Date: {now.strftime('%d')}\n"
        f"Month: {now.strftime('%B')}\n"
        f"Year: {now.strftime('%Y')}\n"
        f"Time: {now.strftime('%H hours :%M minutes :%S seconds')}.\n"
    )

System = f"""Hello, I am {Username}, You are a very accurate and advanced AI chatbot named {Assistantname} which also has real-time up-to-date information from the internet.
*** Do not tell time until I ask, do not talk too much, just answer the question.***
*** Reply in only English, even if the question is in Hindi, reply in English.***
*** Do not provide notes in the output, just answer the question and never mention your training data. ***
"""

# Final system prompt
SystemChatBot = [
    {"role": "system", "content": System},
    {"role": "system", "content": RealtimeInformation()}
]

# Ensure Data folder exists
os.makedirs("Data", exist_ok=True)
chatlog_path = os.path.join("Data", "ChatLog.json")

# Load existing messages or initialize
try:
    with open(chatlog_path, "r") as f:
        message = load(f)
except FileNotFoundError:
    message = []
    with open(chatlog_path, "w") as f:
        dump(message, f)

# Clean up response formatting
def AnswerModifier(Answer):
    lines = Answer.split('\n')
    non_empty_lines = [line.strip() for line in lines if line.strip()]
    return '\n'.join(non_empty_lines)

# Main chatbot function
def Chatbot(Query):
    try:
        with open(chatlog_path, "r") as f:
            message = load(f)

        message.append({"role": "user", "content": Query})

        completion = client.chat.completions.create(
            model="llama3-70b-8192",
            messages=SystemChatBot + message,
            max_tokens=1024,
            temperature=0.7,
            top_p=1,
            stream=True
        )

        Answer = ""
        for chunk in completion:
            content = getattr(chunk.choices[0].delta, "content", "")
            if content:
                Answer += content

        Answer = Answer.replace("</s>", "")
        message.append({"role": "assistant", "content": Answer})

        with open(chatlog_path, "w") as f:
            dump(message, f, indent=4)

        return AnswerModifier(Answer)

    except Exception as e:
        print(f"Error: {e}")
        with open(chatlog_path, "w") as f:
            dump([], f, indent=4)
        return "An error occurred. Please try again."

# Command-line loop
if __name__ == "__main__":
    while True:
        try:
            user_input = input("Enter Your Question: ")
            if user_input.strip().lower() in ["exit", "quit"]:
                break
            print(Chatbot(user_input))
        except KeyboardInterrupt:
            print("\nExiting chatbot.")
            break
