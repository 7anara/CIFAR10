import streamlit as st
import requests

st.title("CIFAR10")
st.header("Загрузите изображение")

api_url = 'http://127.0.0.1:8000/predict'

file = st.file_uploader("Выберите изображение", type=["png","jpg","jpeg"])

if file is not None:
    st.image(file, caption="Загруженное изображение", width=150)

    if st.button("Определить"):
        try:
            files = {"file": file}
            response = requests.post(api_url, files=files, timeout=10)

            if response.status_code == 200:
                result = response.json()

                label = result["label"]
                st.success(f"Модель думает, что это: **{label}**")

            else:
                st.error(f"Ошибка: {response.status_code}")

        except requests.exceptions.RequestException:
            st.error("Не удалось подключиться к API")