from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from io import StringIO
import traceback
import sys
import json
import os
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    api_key=os.getenv("AIPIPE_TOKEN"),
    base_url="https://aipipe.org/openai/v1"
)

class CodeRequest(BaseModel):
    code: str

class ErrorAnalysis(BaseModel):
    error_lines: list[int]

def execute_python_code(code: str):
    old_stdout = sys.stdout
    captured_output = StringIO()
    sys.stdout = captured_output

    try:
        exec(code, {})
        output = captured_output.getvalue()

        return {
            "success": True,
            "output": output
        }

    except Exception:
        output = traceback.format_exc()

        return {
            "success": False,
            "output": output
        }

    finally:
        sys.stdout = old_stdout

def analyze_error_with_ai(code: str, traceback_text: str):
    matches = re.findall(r'line (\d+)', traceback_text)

    if matches:
        return [int(matches[-1])]

    prompt = f"""
You are given Python code and its traceback.

Determine ONLY the line number(s) that directly caused the exception.

Do NOT guess.
Do NOT invent line numbers.
Use ONLY evidence from the traceback.

CODE:
{code}

TRACEBACK:
{traceback_text}

Return JSON only:

{{"error_lines":[1]}}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    data = json.loads(response.choices[0].message.content)

    result = ErrorAnalysis(**data)

    return result.error_lines

@app.get("/")
def home():
    return {"message": "Code Interpreter API Running"}

@app.post("/code-interpreter")
def code_interpreter(request: CodeRequest):
    execution = execute_python_code(request.code)

    if execution["success"]:
        return {
            "error": [],
            "result": execution["output"]
        }

    error_lines = analyze_error_with_ai(
        request.code,
        execution["output"]
    )

    return {
        "error": error_lines,
        "result": execution["output"]
    }