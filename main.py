import os
import requests
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()
client = AzureOpenAI(
    api_version="2024-07-01-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

app = Flask(__name__)

# ===== API Travel =====
def get_weather(destination: str):
    url = f"http://api.openweathermap.org/data/2.5/weather?q={destination}&units=metric&lang=vi&appid={OPENWEATHER_API_KEY}"
    r = requests.get(url)
    if r.status_code == 200:
        data = r.json()
        return {
            "description": data["weather"][0]["description"],
            "temperature": data["main"]["temp"],
            "feels_like": data["main"]["feels_like"]
        }
    return {"error": "Không lấy được thông tin thời tiết"}

def get_flight_price(origin: str, destination: str):
    return {"origin": origin, "destination": destination, "price": "3.500.000 VND", "airline": "Vietnam Airlines"}

def get_hotels(destination: str):
    return [
        {"name": "Khách sạn Biển Xanh", "price": "1.200.000 VND/đêm", "rating": 4.5},
        {"name": "Resort Núi Vàng", "price": "2.000.000 VND/đêm", "rating": 4.8}
    ]
    

functions = [
    {
        "name": "get_weather",
        "description": "Lấy thông tin thời tiết",
        "parameters": {"type": "object", "properties": {"destination": {"type": "string"}}, "required": ["destination"]}
    },
    {
        "name": "get_flight_price",
        "description": "Lấy giá vé máy bay",
        "parameters": {"type": "object", "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}}, "required": ["origin", "destination"]}
    },
    {
        "name": "get_hotels",
        "description": "Lấy danh sách khách sạn",
        "parameters": {"type": "object", "properties": {"destination": {"type": "string"}}, "required": ["destination"]}
    }
]

def call_function(func_name, args):
    if func_name == "get_weather":
        return get_weather(**args)
    elif func_name == "get_flight_price":
        return get_flight_price(**args)
    elif func_name == "get_hotels":
        return get_hotels(**args)
    else:
        return {"error": "Function không tồn tại"}

def process_chat(user_input):
    messages = [
        {"role": "system", "content": "Bạn là trợ lý du lịch thông minh, trả lời dưới dạng HTML với timeline và ảnh nếu có."},
        {"role": "user", "content": user_input}
    ]

    while True:
        response = client.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            messages=messages,
            functions=functions,
            function_call="auto"
        )

        message = response.choices[0].message

        if message.function_call:
            func_name = message.function_call.name
            args = eval(message.function_call.arguments)
            result = call_function(func_name, args)
            messages.append({"role": "function", "name": func_name, "content": str(result)})
        else:
            return message.content

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")
    bot_reply = process_chat(user_message)
    return jsonify({"reply": bot_reply})

if __name__ == "__main__":
    app.run(debug=True)
