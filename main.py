import configparser
from langchain_nvidia_ai_endpoints import ChatNVIDIA

parser = configparser.ConfigParser()
parser.read('enviroment.conf')
API_KEY = parser.get('NVIDIA_CREDENTIALS','API_KEY')

client = ChatNVIDIA(
    model = "qwen/qwen3-coder-480b-a35b-instruct",
    api_key = API_KEY,
    temperature = 0.7,
    top_p = 0.8,
    max_tokens = 4097
)

QUERY = input("Oi, como posso ajudá-lo? ")

while (True):
    for chunk in client.stream([{"role":"user", "content":QUERY}]):
        print(chunk.content,end="")

    input(" ")