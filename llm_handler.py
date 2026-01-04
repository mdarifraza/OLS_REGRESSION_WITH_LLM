from dotenv import load_dotenv
from groq import Groq
import os
load_dotenv()


client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def ask_llm(question, b0=None, b1=None):
    prompt = f"Question: {question}\n"
    if b0 is not None and b1 is not None:
        prompt += f"Regression equation: y = {b1:.2f}x + {b0:.2f}\n"
    prompt += "Explain clearly in simple terms."
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful statistics teacher."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content
