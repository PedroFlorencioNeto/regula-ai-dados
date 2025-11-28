import os
from dotenv import load_dotenv
from supabase import create_client
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import SupabaseVectorStore

# variaveis de ambiente
load_dotenv(dotenv_path='.enviroment')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY')
SUPABASE_URL = os.getenv('SUPABASE_URL')
SUPABASE_KEY = os.getenv('SUPABASE_SERVICE_KEY')
os.environ["DEEPSEEK_API_KEY"] = DEEPSEEK_API_KEY

EMBEDDINGS = OpenAIEmbeddings(model='text-embedding-3-small', openai_api_key=OPENAI_API_KEY)

supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)

vector_store = SupabaseVectorStore(
    client=supabase_client,
    table_name='documents',
    query_name='match_documents',
    embedding=EMBEDDINGS
)

llm = ChatDeepSeek(
    deepseek_api_key=DEEPSEEK_API_KEY,
    model="deepseek-chat",       
    temperature=0.2
)

prompt_template = ChatPromptTemplate.from_template("""
Você é uma IA especialista do Sistema Único de Saúde (SUS), treinada em protocolos oficiais.

Com base APENAS no conteúdo abaixo da base de conhecimento, responda a pergunta do usuário.

BASE DE CONHECIMENTO:
---------------------
{base_conhecimento}

PERGUNTA:
---------
{pergunta}

REGRAS:
- Se a resposta não estiver clara nos documentos, diga: "Desculpe, não sei como te ajudar no momento."
- Responda de forma técnica, como um médico regulador do SUS.
""")

def consulta_rag(query: str):
    
    matched_docs = vector_store.similarity_search(query, k=3)

    base_conhecimento = "\n\n".join([doc.page_content for doc in matched_docs])

    final_prompt = prompt_template.format(
        pergunta=query,
        base_conhecimento=base_conhecimento
    )

    resposta = llm.invoke(final_prompt)

    return resposta.content

if __name__ == "__main__":
    query = input('Pergunte ao Regula.AI >> ')
    resposta = consulta_rag(query)
    print("\n=== RESPOSTA DO REGULA.AI ===\n")
    print(resposta)