import os
from dotenv import load_dotenv

# carregando as variáveis de ambiente
load_dotenv(dotenv_path='.enviroment')
API_KEY = os.getenv('DEEPSEEK_API_KEY')

