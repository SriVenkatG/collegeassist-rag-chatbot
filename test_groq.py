
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("GROQ_MODEL")

print("API key configured:", bool(api_key))
print("Selected model:", model)

try:
    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Say hello"}
        ]
    )

    print("API connection successful!")
    print(response.choices[0].message.content)

except Exception as e:
    print("Error type:", type(e).__name__)
    print("Error:", str(e))
