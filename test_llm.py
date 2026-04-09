import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

def main():
    try:
        client = genai.Client()
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents='Hello'
        )
        print("Success:", response.text[:20])
    except Exception as e:
        print("EXCEPTION TYPE:", type(e))
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
