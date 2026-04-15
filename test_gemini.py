import google.generativeai as genai
import traceback

try:
    genai.configure(api_key="AIzaSyBVKDVhSTaWWSxAGQHp4hMnd6joT8uBRUE")
    with open('out_py2.txt', 'w', encoding='utf-8') as f:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                f.write(m.name + "\n")
except Exception as e:
    with open('out_py2.txt', 'w', encoding='utf-8') as f:
        f.write("ERROR:\n" + traceback.format_exc())
