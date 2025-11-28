import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from supabase.client import Client, create_client
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_community.document_loaders import PyPDFDirectoryLoader

# carregando as variáveis de ambiente
load_dotenv(dotenv_path='.enviroment')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
SUPABASE_URL = os.getenv('SUPABASE_URL')
SUPABASE_KEY = os.getenv('SUPABASE_SERVICE_KEY')

# inicializando supabase
supabase: Client = create_client(SUPABASE_URL,SUPABASE_KEY)

# inicializando modelagem de embeddings
embeddings = OpenAIEmbeddings(model='text-embedding-3-small')

# carregando documentos em PDF da pasta /docs
loader = PyPDFDirectoryLoader('docs')

# dividindo os documentos em múltiplos chunks
documents = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs_split = text_splitter.split_documents(documents)

# realizando ingestao dos chunks no banco de dados vetorial
vector_store = SupabaseVectorStore.from_documents(
    docs_split,
    embeddings,
    client=supabase,
    table_name='documents',
    query_name='match_documents',
    chunk_size=1000
)