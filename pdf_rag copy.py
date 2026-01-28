import os
import shutil
import pandas as pd
import re
import pdfplumber
import ollama
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


from src.database import get_vector_store, clear_database


pdf_file = "./data/ACT_math.pdf"
results_file = "act_baseline_results.csv"
llm_model_name = "llama3.2"
embedding_model_name = "llama3.2" 


def extract_act_questions(pdf_path):
    tagger_llm = ChatOllama(model=llm_model_name)
    all_text = ""
    
    print(f"--- 1. Reading PDF with pdfplumber ---")
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            all_text += page.extract_text() + "\n"


    pattern = r"\n(\d+)\.\s+(?=[A-Z])" 
    parts = re.split(pattern, all_text)


    question_data = parts[1:]
    docs = []
    csv_rows = []
    seen_questions = set()


    print(f"--- 2. Tagging Questions (57% Accuracy Pipeline) ---")
    for i in range(0, len(question_data), 2):
        q_num = question_data[i]
        if q_num in seen_questions:
            continue
        seen_questions.add(q_num)
        

        q_content = question_data[i+1].strip()
        full_question = f"{q_num}. {q_content}"


        tagging_prompt = f"""Analyze this ACT math question:
        "{full_question}"


        1. Classify it into one category: Algebra, Functions, Geometry, Number & Quantity, Statistics & Probability, or Integrating Essential Skills.
        2. Identify the correct answer choice (A-E or F-K) based on the text.


        Respond in exactly this format:
        Category: [Name]
        Answer: [Letter]"""


        try:
            tag_response = tagger_llm.invoke(tagging_prompt).content.strip()
            q_category = tag_response.split("Category:")[1].split("Answer:")[0].strip()
            q_answer = tag_response.split("Answer:")[1].strip()
        except:
            q_category = "Uncategorized"
            q_answer = "N/A"


        docs.append(Document(
            page_content=full_question,
            metadata={
                "question_number": int(q_num),
                "category": q_category, 
                "answer": q_answer,
                "source": "Test 2"      
            }
        ))


        csv_rows.append({
            "Question_Number": q_num,
            "Category": q_category,
            "Answer": q_answer
        })


    pd.DataFrame(csv_rows).to_csv(results_file, index=False)
    return docs


if __name__ == "__main__":
    if os.path.exists(pdf_file):
        print("[✓] Environment sanitized.")
        clear_database()
        

        doc_chunks = extract_act_questions(pdf_file)
        print(f"[✓] Extracted {len(doc_chunks)} items.")
        

        db = get_vector_store()
        db.add_documents(doc_chunks)
        print("[✓] Database synced with app.py metadata.")
    else:
        print(f"Error: Could not find {pdf_file}")