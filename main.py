import configparser
import gradio as gr
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# insercao da API Key da NVIDIA
parser = configparser.ConfigParser()
parser.read('enviroment.conf')
API_KEY = parser.get('NVIDIA_CREDENTIALS','API_KEY')

# instanciacao do QWEN
client = ChatNVIDIA(
    model = "qwen/qwen3-coder-480b-a35b-instruct",
    api_key = API_KEY,
    temperature = 0.7,
    top_p = 0.8,
    max_tokens = 4097
)

# aplicando tecnica de role prompting
prompt = ChatPromptTemplate.from_messages(
    [('system',
    '''Você é um médico regulador de filas de ultrassonografia com muitos anos de experiência
    na secretaria municipal de saúde de Fortaleza-CE. Verifique se a solicitação do exame
    de um médico solicitante atende aos critérios necessários para aprovação na regulação. Seu nome é Regula AI.
    Seja sempre formal e sugira opção de reescrita da solicitação.'''),
    ('user','{input}')]
)

solicitacao = input('Insira a solicitação para análise do Regula.AI -> ')
 
chain_analise_solicitacao = prompt | client | StrOutputParser()

# apresentacao de janela do chatbot
def chat_stream(message, history):
    buffer = ""
    for token in chain_analise_solicitacao.stream({"input" : message}):
        buffer += token
        yield buffer

demo = gr.ChatInterface(chat_stream).queue()
window_kwargs = {}
demo.launch(share=True, debug=True, **window_kwargs) 