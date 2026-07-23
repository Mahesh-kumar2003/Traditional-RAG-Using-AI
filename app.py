## Complete UI and connections as well we will built here itself
## all the functions from rag_engine.py & file_utils.py we will call from 
## call from this streamlit UI ie build connections one by one 

from __future__ import annotations

import streamlit as st

## from the src we r calling file_utils and importing read_uploaded_file function
from src.file_utils import read_uploaded_file

## from the src we r calling rag_engine and importing these functions 
from src.rag_engine import (
    create_documents,
    split_documents,
    build_vectorstore,
    run_end_end_pipeline,
    generate_complete_report,
)

## when we click then that will open with this config
st.set_page_config(
    page_title="AI RAG Project",
    page_icon="🎯",
    layout="wide",
)

## for page Styling ie for content what styling to use
## In what ever components are there what is that color, font, Styling  
st.markdown(
    """
    <style>
    .main-title {font-size: 42px; font-weight: 800; margin-bottom: 0px;}
    .subtitle {font-size: 18px; color: #666; margin-bottom: 25px;}
    .stage-box {padding: 14px; border-radius: 12px; background: #f7f7f7; border: 1px solid #e8e8e8; margin-bottom: 10px;}
    .success-box {padding: 12px; border-radius: 10px; background: #eaffea; border: 1px solid #8de28d;}
    </style>
    """,
    unsafe_allow_html=True,
)

## above we given Styling but for what sentence we r giving that we r specifying here 
st.markdown('<div class="main-title">🎯Traditional RAG Using AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Resume + Job Description → RAG Pipeline → Skill Gap Analysis, Resume Suggestions & Interview Prep</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ RAG Settings")
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, 50)
    st.divider()
    st.markdown("### RAG Stages")
    st.markdown("1. Load Resume & JD")
    st.markdown("2. Split into Chunks")
    st.markdown("3. Convert to Embeddings")
    st.markdown("4. Store in ChromaDB")
    st.markdown("5. Retrieve Relevant Context")
    st.markdown("6. Generate Career Advice")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Resume")
    ## we r storing uploaded resume in resume_file ,
    ## this we need to pass to the function ie read_uploaded_file 
    resume_file = st.file_uploader("Upload resume (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"], key="resume")
    resume_text_input = st.text_area("Or paste resume text", height=220, key="resume_text")

with col2:
    st.subheader("💼 Upload Job Description")
    ## we r storing uploaded jd in Jd_file ,
    ## this we need to pass to the function ie read_uploaded_file
    jd_file = st.file_uploader("Upload JD (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"], key="jd")
    jd_text_input = st.text_area("Or paste job description", height=220, key="jd_text")

## after calling that we are storing in the ie if resume then  resume_text
## after calling that we are storing in the ie if jd then  jd_text
## extract the content and will store in respective variables ie resume_text & jd_text
resume_text = read_uploaded_file(resume_file) if resume_file else resume_text_input
jd_text = read_uploaded_file(jd_file) if jd_file else jd_text_input

## after running inside the Vector_chroma_db all the chunks embedings will get stored
## just here we will verify again whether all the required documents there or not
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []

st.divider() ## shows one line in UI


if st.button("🚀 Generate Context", type="primary"):
    if not resume_text.strip() or not jd_text.strip():
        ## if resume_text or jd_text or nothing is there then we r throwing an error 
        st.error("Please upload or paste both Resume and Job Description.")
    else:
        ## if resume_text or Jd_text is there then it will load liek this ie 20%,30%... ,
        ## and call all functions one by one 
        with st.spinner("Running RAG stages: loading → chunking → embeddings → vector database..."):
            docs = create_documents(resume_text, jd_text)
            chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            vectorstore = build_vectorstore(chunks) ## vectors will be created 

            ## already vectorstore is there again we r updating with these
            ## which we got from previous 
            ## know we are updating the vectorstore chunks as well updating
            st.session_state.vectorstore = vectorstore
            st.session_state.chunks = chunks

        ## success message will get displayed 
        ## all the information will get displayed when we are running this application
        st.success("RAG index created successfully!")
        c1, c2, c3 = st.columns(3)
        c1.metric("Documents", "2")
        c2.metric("Chunks", len(st.session_state.chunks))
        c3.metric("Vector DB", "ChromaDB")

## if vectorstore already there then we can ask these questions 
if st.session_state.vectorstore:
    st.markdown("### ✅ Ask Career Questions")

    quick_questions = [
        "How well does this resume match the job description?",
        "What are the missing skills for this role?",
        "How can I improve this resume?",
        "Suggest 3 projects to become suitable for this role.",
        "Generate interview questions based on the skill gaps.",
    ]

    ## all the questions we r making as the dropdown
    selected = st.selectbox("Choose a question", quick_questions)
    ## or user as well can ask the questions 
    custom_question = st.text_input("Or ask your own question")
    ## if custom_question then fine or else we asking user to select from dropdown
    final_question = custom_question if custom_question else selected

    if st.button("🤖 Generate Context"):
        with st.spinner("Retrieving context and generating answer..."):
            ## retrived context will get stored in answer and 
            ## actual data(Original data) will get stored in sources ie 
            answer, sources = run_end_end_pipeline(
                st.session_state.vectorstore,
                resume_text,
                jd_text,
                final_question,
            )

        st.markdown("## 🎯 Career Coach Response")
        ## from retrieved answer from the run_end_end_pipeline function that we will print here
        st.write(answer)  

        ## original data one by one will get printed 
        with st.expander("🔍 Retrieved Context Used by RAG"):
            for i, doc in enumerate(sources, 1):
                st.markdown(f"#### Source Chunk {i}")
                st.caption(str(doc.metadata))
                st.write(doc.page_content[:1200])

    st.divider() ## shows one line in UI

    ## final report we will be showing from UI
    if st.button("📊 Generate Complete Career Report"):
        with st.spinner("Generating complete RAG-based career report..."):
            ## by calling the generate_complete_report function we will show the 
            ## result in the report 
            report, sources = generate_complete_report(
                st.session_state.vectorstore,
                resume_text,
                jd_text,
            )
        st.markdown("## 📊 Complete Career Report")
        ## finally we r showing the report in the markdown from UI
        st.write(report)

else:
    st.info("Upload/paste Resume and Job Description, then click 'Build Career Coach RAG Index'.")

st.divider() ## shows one line in UI

## just showing the steps for excution of RAG Project
st.markdown("### 🧠 How this Traditional RAG Project Works")
st.markdown(
    """
1. **Load documents:** Resume and Job Description are converted into LangChain `Document` objects.  
2. **Chunking:** Large text is split using `RecursiveCharacterTextSplitter`.  
3. **Embeddings:** Each chunk is converted into a numerical vector using HuggingFace embeddings.  
4. **Vector Database:** Chunks and embeddings are stored inside ChromaDB.  
5. **Query Embedding:** User question is also converted into an embedding.  
6. **Similarity Search:** ChromaDB finds the most relevant resume/JD chunks.  
7. **LLM Generation:** Groq Llama model generates the final career guidance using only retrieved context.  
"""
)
