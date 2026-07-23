## To read any type of file ie pdf,docs,txt any file 

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from pypdf import PdfReader
import docx2txt


## coming from Frontend that will read here 
def read_uploaded_file(uploaded_file) -> str:
    """Read txt, pdf, or docx uploaded from Streamlit."""
    ## if file not uploaded then it will be empty 
    ## to handle worst case senarios 
    if uploaded_file is None:
        return ""
    
    ## To read file 1st we will extract the suffix ie .pdf or .txt or .docx
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".txt":
        return uploaded_file.read().decode("utf-8", errors="ignore")
    
    ## just we are storing in temp location ie uploaded file we r storing in temperary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    if suffix == ".pdf":
        reader = PdfReader(tmp_path) ## after storing in tem path from previous we r passing here 
        text = []
        for page in reader.pages:
            ## reading page by page and extracting content 
            text.append(page.extract_text() or "") ## page empty condition as well checking here 
        return "\n".join(text) ## all the extracted content we r appending to text list
    
    if suffix == ".docx":
        return docx2txt.process(tmp_path)
    
    raise ValueError("Unsupported file type. Please upload .txt, .pdf, or .docx")