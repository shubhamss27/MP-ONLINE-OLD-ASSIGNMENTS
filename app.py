import os
import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(page_title="BBMS RAG Chatbot", page_icon="🩸", layout="centered")
st.title("🩸 Blood Bank Management System (BBMS) Chatbot")
st.caption("Powered by LangChain, FAISS Vector Index, and Google Gemini AI")

# ============================================================
# API KEY & VECTOR STORE INITIALIZATION
# ============================================================
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Enter Google Gemini API Key:", type="password")

@st.cache_resource
def setup_rag_pipeline():
    sample_kb_text = """
    SECTION 1: SYSTEM OVERVIEW AND GOALS
    The Blood Bank Management System (BBMS) is a web application designed to track blood inventories, donor registrations, and hospital request fulfillment. Its main objective is to reduce blood waste and speed up emergency donor matching.

    SECTION 2: BLOOD GROUPS AND DONOR TRACKING
    The platform tracks eight main blood categories: A positive, A negative, B positive, B negative, AB positive, AB negative, O positive, and O negative. It monitors component shelf life, storage temperatures, and donor eligibility intervals.

    SECTION 3: USER ROLES AND PERMISSIONS
    There are three primary user roles in the system. System Administrators manage system settings and user accounts. Donors can view donation history and schedule appointments. Hospital users can create emergency requests for specific blood bags.

    SECTION 4: SECURITY, AUTHENTICATION AND PRIVACY
    Security features include JSON Web Token (JWT) based user authentication, role-based access control (RBAC), and SSL/TLS transmission encryption. Sensitive donor health records are encrypted at rest following strict data protection standards.
    """
    
    with open("sample_knowledge_base.txt", "w") as f:
        f.write(sample_kb_text)

    loader = TextLoader("sample_knowledge_base.txt")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=20)
    docs = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 2})

retriever = setup_rag_pipeline()

# ============================================================
# CHAT INTERFACE & SESSION STATE
# ============================================================
# ============================================================
# CHAT INTERFACE & SESSION STATE
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your BBMS AI assistant. Ask me anything about system features, user roles, security, or blood tracking!"}
    ]

# Display Chat History
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# User Input Box
if user_query := st.chat_input("Ask a question..."):
    if not api_key:
        st.error("Please paste your Google Gemini API Key in the sidebar to activate the AI!")
        st.stop()

    # Store User Message
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    # Generate Response using FAISS Context + Gemini AI
    with st.chat_message("assistant"):
        with st.spinner("Retrieving facts & generating response..."):
            try:
                # 1. Retrieve top matching context chunks from FAISS
                retrieved_docs = retriever.invoke(user_query)
                context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])

                # 2. Initialize Gemini LLM using active model version
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash",
                    google_api_key=api_key,
                    temperature=0.3
                )

                # 3. Create Grounded RAG Prompt
                prompt = f"""
You are an expert AI assistant for the Blood Bank Management System (BBMS).
Use the provided document context below to answer the user query accurately and concisely.
If the information is not in the context, say 'I could not find that information in the BBMS documentation.'

Context:
{context_text}

User Question: {user_query}
"""

                # 4. Generate AI Answer
                ai_response = llm.invoke(prompt)
                answer = ai_response.content
                st.write(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    st.warning("⚠️ Google Gemini API rate limit reached. Please wait ~1 minute before asking another question!")
                else:
                    st.error(f"An error occurred: {str(e)}")