import os, sys
from dotenv import load_dotenv
from groq import Groq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

msgs = [{"role": "user", "content": "Reply with exactly: OK"}]
for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
    for kwargs in ({"reasoning_effort": "low"}, {}):
        try:
            r = client.chat.completions.create(
                model=model, messages=msgs, temperature=0, max_completion_tokens=400, **kwargs)
            print(f"{model} {kwargs or '(no extra args)'} -> {r.choices[0].message.content!r}")
            break
        except Exception as e:
            print(f"{model} {kwargs or '(no extra args)'} FAILED: {str(e)[:200]}")