import streamlit as st
from chatbot import get_bot_reply

st.set_page_config(page_title="Travel Planner Bot", page_icon="🌍")
st.title("🌍 Travel Planner Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "Bạn là trợ lý du lịch thông minh, có thể tra cứu thời tiết, tin tức, lên kế hoạch tối ưu."}
    ]

# Hiển thị lịch sử chat
for msg in st.session_state.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# Nhập tin nhắn mới
if prompt := st.chat_input("Nhập tin nhắn..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply = get_bot_reply(st.session_state.messages)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
