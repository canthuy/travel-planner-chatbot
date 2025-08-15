import os
import streamlit as st
from dotenv import load_dotenv
from openai import AzureOpenAI
import json

# Load biến môi trường
load_dotenv()

# Khởi tạo Azure OpenAI client
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-15-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
)

# Hàm giả lập API thời tiết
def get_weather(location: str, date: str):
    return {"location": location, "date": date, "forecast": "Sunny", "temp": 30}

# Hàm giả lập API tin tức du lịch
def get_travel_news(location: str):
    return {"location": location, "news": f"Festival mùa hè sắp diễn ra tại {location}!"}

# Hàm giả lập API gợi ý địa điểm
def get_suggested_places(location: str):
    return {"location": location, "places": ["Bãi biển X", "Chợ đêm Y", "Bảo tàng Z"]}

# Định nghĩa function schema cho GPT
functions = [
    {
        "name": "get_weather",
        "description": "Lấy thông tin thời tiết",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["location", "date"],
        },
    },
    {
        "name": "get_travel_news",
        "description": "Lấy tin tức du lịch",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
            },
            "required": ["location"],
        },
    },
    {
        "name": "get_suggested_places",
        "description": "Gợi ý địa điểm du lịch",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
            },
            "required": ["location"],
        },
    },
]

# Streamlit UI
st.set_page_config(page_title="Travel Planning Chatbot", page_icon="🌍")
st.title("🌍 Travel Planning Chatbot")

# Lưu lịch sử hội thoại trong session
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị hội thoại trước đó
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Nhập câu hỏi mới
if prompt := st.chat_input("Nhập câu hỏi du lịch của bạn..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Gửi yêu cầu tới GPT
    response = client.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        messages=st.session_state.messages,
        tools=[{"type": "function", "function": f} for f in functions],
        tool_choice="auto"
    )

    message = response.choices[0].message

    # Nếu GPT gọi function
    if message.tool_calls:
        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            if func_name == "get_weather":
                result = get_weather(**args)
            elif func_name == "get_travel_news":
                result = get_travel_news(**args)
            elif func_name == "get_suggested_places":
                result = get_suggested_places(**args)
            else:
                result = {"error": "Function not found"}

            # Thêm kết quả function vào hội thoại
            st.session_state.messages.append({
                "role": "function",
                "name": func_name,
                "content": json.dumps(result)
            })

            # Gọi lại GPT để trả lời cuối cùng
            follow_up = client.chat.completions.create(
                model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
                messages=st.session_state.messages
            )
            final_msg = follow_up.choices[0].message.content
            st.session_state.messages.append({"role": "assistant", "content": final_msg})
            with st.chat_message("assistant"):
                st.markdown(final_msg)
    else:
        # Nếu GPT trả lời trực tiếp
        reply = message.content
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)
