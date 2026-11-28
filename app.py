import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

# 1. Load API key and initialize the Gemini client
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. Helper function to extract text from an uploaded PDF
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

# 3. Build the Streamlit Web Interface
st.set_page_config(page_title="AI Document Q&A Assistant", page_icon="🤖")
st.title("🤖 AI Document Q&A Assistant")
st.write("Upload a PDF and ask questions powered by Google Gemini.")

uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])

if uploaded_file:
    with st.spinner("Extracting text from PDF..."):
        document_text = extract_text_from_pdf(uploaded_file)
    st.success(f"Loaded {len(document_text)} characters from document!")

    user_question = st.text_input("Ask a question about this document:")

    if st.button("Get Answer") and user_question:
        with st.spinner("Generating response..."):
            system_instruction = (
                "You are a precise AI assistant. Answer the user's question "
                "using ONLY the provided document context. If the answer is not "
                "in the document, say 'I cannot find that information in the document.'"
            )

            prompt = f"Document Context:\n{document_text[:30000]}\n\nQuestion: {user_question}"

            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.2,
                    ),
                )
                st.subheader("Answer:")
                st.write(response.text)
            except Exception as e:
                st.error(f"API Error: {e}")
