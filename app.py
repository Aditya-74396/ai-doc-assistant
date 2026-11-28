
import os
import time
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types
from io import BytesIO

# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Document Q&A Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Document Q&A Assistant")
st.write(
    "Upload a PDF and ask questions powered by Google Gemini."
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key is not configured.")
    st.stop()

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.8-flash"


# --------------------------------------------------
# 2. PDF TEXT EXTRACTION
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def extract_text_from_pdf(pdf_bytes):

    reader = PdfReader(BytesIO(pdf_bytes))

    text = ""

    for page_number, page in enumerate(reader.pages, start=1):

        extracted = page.extract_text()

        if extracted:
            text += f"\n[Page {page_number}]\n"
            text += extracted + "\n"

    return text


# --------------------------------------------------
# 3. GEMINI API WITH RETRY HANDLING
# --------------------------------------------------

def generate_answer(document_text, user_question):

    system_instruction = (
        "You are a precise document question-answering assistant. "
        "Answer using ONLY the provided document context. "
        "Do not invent facts or use outside knowledge. "
        "If the answer is unavailable, say: "
        "'I cannot find that information in the document.' "
        "Keep answers clear, accurate and well organized."
    )

    prompt = f"""
DOCUMENT CONTEXT:

{document_text[:30000]}

USER QUESTION:

{user_question}

Provide an accurate answer based only on the document.
"""

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    max_output_tokens=600,
                ),
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            return response.text

        except Exception as e:

            error_message = str(e).upper()

            temporary_errors = (
                "503",
                "UNAVAILABLE",
                "429",
                "RESOURCE_EXHAUSTED",
                "500",
                "502",
                "504",
                "INTERNAL",
            )

            is_temporary = any(
                error in error_message
                for error in temporary_errors
            )

            if is_temporary and attempt < 2:

                wait_time = 2 ** attempt

                time.sleep(wait_time)

                continue

            raise e


# --------------------------------------------------
# 4. STREAMLIT PDF UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF file",
    type=["pdf"],
    help="Upload a text-based PDF document."
)

if uploaded_file:

    pdf_bytes = uploaded_file.getvalue()

    if len(pdf_bytes) > 20 * 1024 * 1024:
        st.error("PDF size exceeds the 20 MB application limit.")
        st.stop()

    with st.spinner("Extracting PDF text..."):

        try:
            document_text = extract_text_from_pdf(pdf_bytes)

        except Exception as e:
            st.error(f"PDF extraction failed: {e}")
            st.stop()

    if not document_text.strip():

        st.error(
            "No readable text found. "
            "This PDF may contain scanned images."
        )

        st.stop()

    st.success(
        f"PDF loaded successfully! "
        f"{len(document_text)} characters extracted."
    )

    with st.expander("Preview extracted document text"):

        st.text(document_text[:2000])

    # --------------------------------------------------
    # 5. QUESTION AND ANSWER
    # --------------------------------------------------

    with st.form("question_form"):

        user_question = st.text_input(
            "Ask a question about this document:",
            placeholder="Example: Summarize this document."
        )

        submit_button = st.form_submit_button(
            "Get Answer",
            type="primary"
        )

    if submit_button:

        if not user_question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Gemini is generating your answer..."):

                try:

                    answer = generate_answer(
                        document_text,
                        user_question.strip()
                    )

                    st.subheader("Answer")

                    st.markdown(answer)

                except Exception as e:

                    error_message = str(e)
                    error_upper = error_message.upper()

                    if "503" in error_upper or "UNAVAILABLE" in error_upper:

                        st.error(
                            "Gemini is temporarily experiencing "
                            "high demand. Please try again later."
                        )

                    elif "429" in error_upper or "RESOURCE_EXHAUSTED" in error_upper:

                        st.error(
                            "Gemini API quota or rate limit reached. "
                            "Please check your API usage and try again later."
                        )

                    elif "404" in error_upper or "NOT_FOUND" in error_upper:

                        st.error(
                            "The configured Gemini model is unavailable. "
                            "Check the model name in app.py."
                        )

                    else:

                        st.error(f"API Error: {error_message}")
