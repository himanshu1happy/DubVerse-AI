
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

english_dialogue = """
Hello, how are you?
I am going to the market.
Please wait for me.
"""

prompt = f"""
You are a professional English-to-Hindi dubbing translator.

Translate the following dialogue into natural spoken Hindi.

Rules:
1. Preserve the original meaning.
2. Use simple conversational Hindi.
3. Do not explain anything.
4. Do not add headings or numbering.
5. Return only the translated dialogue.
6. Keep each translated sentence on a separate line.

English dialogue:
{english_dialogue}
"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

print(response.text)
