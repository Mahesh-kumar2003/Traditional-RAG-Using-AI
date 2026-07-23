import os
import shutil
from pathlib import Path
from typing import List, Tuple
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pathlib import Path


load_dotenv()
DB_dir = "/tmp/chroma_db"

Path(DB_dir).mkdir(parents=True, exist_ok=True)


## Data ingestion pipeline 
DB_dir = "Vector_chroma_db"

def get_llm(model: str = "llama-3.1-8b-instant", temperature: float = 0):
    try:
        api_key = os.getenv("GROQ_API_KEY")
    except:
        print("Model not loaded")

    return ChatGroq(model = model, temperature = temperature)

## loading the embeddings should run at runtime
## when we call this function then embeddings will get created 
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

## when we loading file then related to that file metadata as well we need to load 
## which returns this function we are specifying here it self ie list of Documents 
def load_text_file(file_path: str, source_name: str, doc_type: str) -> List[Document]: 
    path = Path(file_path)
    text = path.read_text(encoding= "utf-8", errors= 'ignore')

    ## after reading text we are arraning in Document format
    return [Document(page_content=text, 
                     metadata = {'source' : source_name, 'doc_type': doc_type})]

## not only the uploading pdf,docx,text files they can upload text as well 
## complete text we r making in Documents format (because we for splitting or embeddings data should be in documents only.)
## we r converting langchain based document format
def create_documents(resume_text: str, jd_text: str) -> List[Document]:
    return [Document(page_content=resume_text,
                     metadata = {'source': "uploaded_resume", "doc_type" : "resume"}),
                     
            Document(page_content=jd_text,
                     metadata = {'source' : "uploaded_jd", "doc_type" : "JD"})]

## when the document loads then file format will be list of documents 
## so here we are mentioning as list of documents
def split_documents(docs: List[Document], chunk_size:int = 1000,
                    chunk_overlap:int = 150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size,
                                   chunk_overlap = chunk_overlap,
                                   separators= ["\n\n","\n",".",""], ## ie splits based on paragraph , sentence , words ,characters
    )
    return splitter.split_documents(docs)

## chunks also will be in Document format
## creating vectors and storing the directory which we had mentioned 
def build_vectorstore(chunks: List[Document], persist_directory:str = DB_dir):
    if Path(persist_directory).exists():
        shutil.rmtree(persist_directory) ## if directory exists then we are asking to load that directory

    ## initialising the ChromaDB and defining the format to store all related files 
    ## 1st chunks will get stored in documents , same we r passing to embeddings ,
    ## storing in directory finally giving one name ie Collection name = End_End_rag
    Vectorstore = Chroma.from_documents(documents=chunks,
                                        embedding=get_embeddings(),
                                        persist_directory=persist_directory,
                                        collection_name="End_End_rag")
    return Vectorstore


## Data Retrieval Pipeline 
## top similar values retrieving from vectorstore ie 3 
def retrive_context(vectorstore, query:str , k:int =3):
    retriever = vectorstore.as_retriever(search_kwargs = {'k' : k})
    docs = retriever.invoke(query)
    ## inside d there will be metadata page_content both will be there 
    context = "\n\n".join([doc.page_content for doc in docs])
    return context, docs


## ************ more important
## these two functions will get called separately from the UI (run_end_end_pipeline & generate_complete_report)
## calling all above functions one by one 
def run_end_end_pipeline(vectorstore, resume_text:str, jd_text:str, question:str):
    llm = get_llm()
    retrieval_query = f"""Resume content and jD content relavent to the career
    coaching question"""
    context, source_docs = retrive_context(vectorstore, retrieval_query, k = 3)

    prompt = ChatPromptTemplate.from_template("""
You are an expert AI Career Coach for students, freshers and working professionals.
Use Only the given context from the resume and job description.
Do not invent skills, experience or job requirements.

CONTEXT:
{context}
                                              
USER QUESTION
{question}
                                              
Give a clear, practical answer with these sections when relevant:
1. Current Match Summary
2. Strengths
3. Missing Skills / Gaps
4. Recommended Projects
5. Suggested Projects
6. Interview Preparation Tips
                                           
Keep the answer simple, actionable and beginner-friendly.
""")
    
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"context": context, "question": question})
    return answer, source_docs

def generate_complete_report(vectorstore, resume_text: str, jd_text: str):
    question = """
    Analyze this resume against this job description. Provide ATS-style score, skill match,
    resume improvement suggestions, project suggestions, and interview questions.
    """
    return run_end_end_pipeline(vectorstore,resume_text, jd_text, question)

