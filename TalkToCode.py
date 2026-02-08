from fileinput import filename
import streamlit as st
import time
import os
import shutil
import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import json
from google.generativeai import types
import subprocess
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from OpenAIClient import generate_content
import io
from docx import Document
import re


# --- AGENTIC AI MODULES ---
class CodeSearchAgent:
    def __init__(self, embedding_model, chroma_client, collection):
        self.embedding_model = embedding_model
        self.collection = collection
    def search(self, query_text, n_results=2):
        query_embedding = self.embedding_model.encode(query_text).tolist()
        results = self.collection.query(query_embeddings=[query_embedding], n_results=n_results)
        matched = []
        for i, doc in enumerate(results["metadatas"][0]):
            matched.append({"path": doc["path"], "content": doc["content"]})
        return matched

class CodeReviewAgent:
    def __init__(self, llm, coding_standard=None):
        self.llm = llm
        self.coding_standard = coding_standard
    def review(self, code, file_path=None):
        if self.coding_standard:
            instruction = f"Coding Standard:\n{self.coding_standard}\n\nReview the code below according to the coding standard. List any violations, suggestions, and improvements."
        else:
            instruction = "Review the code below according to best practices, common coding standards, and your own knowledge. List any violations, suggestions, and improvements."
        prompt = f"{instruction}\n\nCode:\n{code}"
        review_text = self.llm(prompt)
        return review_text

class CodeRefactorAgent:
    def __init__(self, llm):
        self.llm = llm

    def refactor(self, code, review_comment, file_path):
        prompt = (
            f"You are a code refactoring assistant.\n"
            f"Review Comments:\n{review_comment}\n"
            f"Original Code:\n{code}\n\n"
            "Based on the review comments above, refactor the code to address the issues and improve it. "
            "Return only the improved code. Do not include explanations."
        )
        improved_code = self.llm(prompt)
        # Try to extract code block if LLM returns markdown
        code_match = re.search(r"```(?:\w*\n)?(.*?)```", improved_code, re.DOTALL)
        if code_match:
            improved_code = code_match.group(1).strip()
            return improved_code

class CodingStandardExtractionAgent:
    def __init__(self, llm):
        self.llm = llm
    def extract(self, doc):
        prompt = f"Summarize the following coding standard document into key actionable rules for code review.\n\n{doc}"
        return self.llm(prompt)

class ReportGenerationAgent:
    def __init__(self):
        pass
    def generate_word_report(self, all_reviews):
        doc = Document()
        doc.add_heading('Code Review Report', 0)
        for review in all_reviews:
            for line in review.split('\n'):
                if line.startswith('File:'):
                    doc.add_heading(line, level=1)
                elif line.startswith('Code:'):
                    doc.add_heading('Code:', level=2)
                elif line.startswith('Review:'):
                    doc.add_heading('Review:', level=2)
                else:
                    doc.add_paragraph(line)
            doc.add_paragraph('---')
        doc_stream = io.BytesIO()
        doc.save(doc_stream)
        doc_stream.seek(0)
        return doc_stream

class UserInteractionAgent:
    def __init__(self, chat_history):
        self.chat_history = chat_history
    def chat(self, user_input, llm):
        response = llm(user_input)
        self.chat_history.append({"user": user_input, "response": response})
        return response

class TaskOrchestrationAgent:
    def __init__(self, search_agent, review_agent, refactor_agent, report_agent, coding_standard_agent):
        self.search_agent = search_agent
        self.review_agent = review_agent
        self.refactor_agent = refactor_agent
        self.report_agent = report_agent
        self.coding_standard_agent = coding_standard_agent
        self.memory = {"reviewed_files": set(), "pending_suggestions": {}}
    def review_and_refactor(self, code_files):
        all_reviews = []
        for file in code_files:
            file_path = file["path"]
            file_content = file["content"]
            # Chunk large files
            chunks = [file_content[i:i+3000] for i in range(0, len(file_content), 3000)]
            file_reviews = []
            for idx, chunk in enumerate(chunks):
                review = self.review_agent.review(chunk, file_path)
                file_reviews.append(f"File: {file_path}{' (Part '+str(idx+1)+')' if len(chunks)>1 else ''}\nCode:\n{chunk}\nReview:\n{review}\n\n")
                # Store for possible refactor
                self.memory["pending_suggestions"][file_path] = review
            all_reviews.extend(file_reviews)
        return all_reviews
    def refactor_files(self, code_files, user_approval_callback):
        for file in code_files:
            file_path = file["path"]
            file_content = file["content"]
            review = self.memory["pending_suggestions"].get(file_path, "")
            improved_code = self.refactor_agent.refactor(file_content, review, file_path)
            # Ask for user approval
            if user_approval_callback(file_path, improved_code):
                with open(file_path, "a", encoding="utf-8") as f:
                    f.write(f"\n# <old code>\n{file_content}\n# </old code>\n\n{improved_code}")


# Set page layout to wide
st.set_page_config(layout="wide")

# Create two columns
left_col, right_col = st.columns(2)

# Initialize chat history
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []

file_to_refactor=None
# Left Side - Inputs
with left_col:
    st.header("User Input")

    # Mode selection: Talk to code or Review entire code
    mode = st.selectbox("Select Mode", ["Talk to code", "Review entire code", "Refactor Code"])

    # Text inputs
    REPO_PATH = st.text_input("Enter repository path")
    language = st.selectbox("Choose language", ["Select", "Java", "Python"])
    vectorDBpath = os.path.join(os.getcwd(), "vectorDB")
    st.write(f"Vector DB will be created at: {vectorDBpath}")
    input = ""
    coding_standard_doc = None
    coding_review_doc = None
    file_path_to_refactor = None
    refactored_code = None
    if mode == "Talk to code":
        input = st.text_input("Enter query")
    elif mode == "Review entire code":
        coding_standard_doc = None
        st.write("Provide coding standard document (optional):")
        coding_standard_file = st.file_uploader("Upload coding standard document (optional)", type=["txt", "md", "pdf"])
        # Read file content if uploaded
        if coding_standard_file is not None:
            try:
                file_bytes = coding_standard_file.read()
                try:
                    coding_standard_doc = file_bytes.decode('utf-8')
                except Exception:
                    coding_standard_doc = "[Uploaded file is binary or not UTF-8 text. Please provide a text-based coding standard or paste content into the text area.]"
            except Exception as e:
                st.error(f"Error reading uploaded file: {e}")
    elif mode == "Refactor Code":
        submit_approval = st.button(
            "Submit Approval",
            key=f"submit_approval_{filename}"
        )
        coding_review_doc = None
        st.write("Provide review document:")
        coding_review_file = st.file_uploader("Upload coding review document", type=["txt", "md", "pdf"])
        # Read file content if uploaded
        if coding_review_file is not None:
            try:
                file_bytes = coding_review_file.read()
                try:
                    coding_review_doc = file_bytes.decode('utf-8')
                except Exception:
                    coding_review_doc = "[Uploaded file is binary or not UTF-8 text. Please provide a text-based coding review or paste content into the text area.]"
            except Exception as e:
                st.error(f"Error reading uploaded file: {e}")
        file_path_to_refactor = st.text_input("Enter file path to refactor")

    # Dropdown selection
    LLM = st.selectbox("Select LLM", ["OpenAI", "gemini-pro", "Code Llama"])

    # Show password field for API keys or local model path based on LLM selection
    api_key = None
    LOCAL_MODEL_PATH = None
    if LLM == "gemini-pro":
        api_key = st.text_input("Enter Google API key", type="password")
    if LLM == "OpenAI":
        api_key = st.text_input("Enter OpenAI API key", type="password")
    if LLM == "Code Llama":
        LOCAL_MODEL_PATH = st.text_input("Enter local model path")

    # Submit button
    submit = st.button("Submit")

    # Clear chat history button
    clear_chat = st.button("Clear Chat History")

    st.markdown("---")
    st.subheader("Agents in Use")
    if submit:
        agents_in_use = []
        if mode == "Talk to code":
            agents_in_use.append("User Interaction Agent")
            agents_in_use.append("Code Search Agent")
        elif mode == "Review entire code":
            if coding_standard_doc:
                agents_in_use.append("Coding Standard Extraction Agent")
            agents_in_use.extend([
                "Code Search Agent",
                "Code Review Agent",
                "Report Generation Agent",
                "Task Orchestration Agent"
            ])
        for name in agents_in_use:
            st.write(f"- {name}")

# Right Side - Streaming Output
if submit:
    with right_col:
        st.header("Output")

        if not os.path.exists(vectorDBpath):
            os.makedirs(vectorDBpath)
        print("vectordb path created")

        # Load SentenceTransformer for embedding code
        #embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        embedding_model = SentenceTransformer("C:\\data\\model\\all-MiniLM-L6-v2")

        # Initialize ChromaDB storage
        chroma_client = chromadb.PersistentClient(path=vectorDBpath)
        collection = chroma_client.get_or_create_collection(name="code_embeddings")

        # Function to load and store code files
        def load_files(repo_path):
            file_contents = []

            lan = None
            if language == "Java":
                lan = ".java"
            if language == "Python":
                lan = ".py"

            for root, _, files in os.walk(repo_path):
                for file in files:
                    if file.endswith(lan):
                        file_path = os.path.join(root, file)
                        try:
                            with open(file_path, "r", encoding="utf-8") as f:
                                content = f.read()
                            file_contents.append({"path": file_path, "content": content})
                        except Exception as e:
                            print(f"Error reading {file_path}: {e}")

            return file_contents

        # Store Python files in ChromaDB
        code_files = load_files(REPO_PATH)

        for i, file in enumerate(code_files):
            embedding = embedding_model.encode(file["content"]).tolist()
            collection.add(
                ids=[str(i)],  # Unique ID
                embeddings=[embedding],  # Code embedding
                metadatas=[{"path": file["path"], "content": file["content"]}]  # Store file path & content
            )

        print(" Code embeddings stored in ChromaDB.")

        # --- Initialize agent classes ---
        search_agent = CodeSearchAgent(embedding_model, chroma_client, collection)
        review_agent = CodeReviewAgent(lambda prompt: generate_content(prompt), coding_standard_doc)
        refactor_agent = CodeRefactorAgent(lambda prompt: generate_content(prompt))
        coding_standard_agent = CodingStandardExtractionAgent(lambda prompt: generate_content(prompt))
        report_agent = ReportGenerationAgent()
        if 'chat_history' not in st.session_state:
            st.session_state['chat_history'] = []
        chat_agent = UserInteractionAgent(st.session_state['chat_history'])
        orchestrator = TaskOrchestrationAgent(search_agent, review_agent, refactor_agent, report_agent, coding_standard_agent)
        # --- End initialize agent classes ---

        def query_codellama_with_context(user_query):
            """Retrieve similar code snippets and ask CodeLlama to generate improved code."""

            # Retrieve similar code from ChromaDB
            relevant_code = search_agent.search(user_query, n_results=2)

            # Create a prompt for CodeLlama
            prompt = f"### Task: {user_query}\n\n"
            for code in relevant_code:
                prompt += f"# From {code['path']}\n{code['content'][:500]}...\n"  # Append retrieved code snippets as context
            prompt += "\n### use response from user query and provide best answer and provide reference file name and code:\n"

            # Get CodeLlama's response
            response = None
            if LLM == "gemini-pro": 
                genai.configure(api_key=api_key) 
                model = genai.GenerativeModel("gemini-2.0-pro-exp-02-05")
                response = model.generate_content(prompt)
            if LLM == "OpenAI": 
                response = generate_content(prompt)
            if LLM == "Code Llama":
                tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
                model = AutoModelForCausalLM.from_pretrained(
                    LOCAL_MODEL_PATH, torch_dtype="auto", device_map="auto"
                )
                device = "cuda" if torch.cuda.is_available() else "cpu"  # Use CPU if no GPU is available
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                output = model.generate(**inputs, max_length=9999)
                response = tokenizer.decode(output[0], skip_special_tokens=True)

            return response

        # Example Query
        if mode == "Talk to code":
            # Use Code Search Agent to find relevant code context
            search_results = search_agent.search(input, n_results=3)
            context_snippets = "\n\n".join([f"# From {r['path']}\n{r['content'][:500]}..." for r in search_results])
            # Use User Interaction Agent to answer user query with context
            enhanced_prompt = f"User Query: {input}\n\nRelevant Code Context:\n{context_snippets}\n\nProvide a helpful, detailed answer to the user's query using the code context above."
            chat_response = chat_agent.chat(enhanced_prompt, lambda prompt: generate_content(prompt))
            st.write(f"<p style='color:darkblue; font-size:1.1em;'><strong>User:</strong> {input}</p>", unsafe_allow_html=True)
            st.write(f"**Response:** {chat_response}")

            # Add user query and response to chat history
            st.session_state['chat_history'].append({"user": input, "response": chat_response})

            # Display chat history
            for chat in st.session_state['chat_history']:
                # Display chat history
                st.write(f"<p style='color:darkblue; font-size:1.1em;'><strong>User:</strong> {chat['user']}</p>", unsafe_allow_html=True)

                st.write(f"**Response:** {chat['response']}")
            
            st.success("\n Processing Complete!")
        # --- Review entire code workflow using vector search ---
        # --- Review entire code workflow: file-by-file, chunk large files ---
        def split_file_into_chunks(file_content, chunk_size=300):
            lines = file_content.splitlines()
            return ["\n".join(lines[i:i+chunk_size]) for i in range(0, len(lines), chunk_size)]

        if mode == "Review entire code":
            st.subheader("Code Review Results")
            all_reviews = []
            # Use uploaded coding standard or fallback to generic instruction
            if coding_standard_doc is not None and coding_standard_doc.strip():
                review_instruction = f"Coding Standard:\n{coding_standard_doc}\n\nReview the code below according to the coding standard. List any violations, suggestions, and improvements."
            else:
                review_instruction = "Review the code below according to best practices, common coding standards, and your own knowledge. List any violations, suggestions, and improvements."
            for file in code_files:
                file_path = file["path"]
                file_content = file["content"]
                chunks = split_file_into_chunks(file_content, chunk_size=300)
                file_review = []
                for idx, chunk in enumerate(chunks):
                    st.markdown(f"**File:** `{file_path}`{' (Part '+str(idx+1)+')' if len(chunks)>1 else ''}")
                    st.code(chunk)
                    review_prompt = f"{review_instruction}\n\nCode:\n{chunk}"
                    if LLM == "gemini-pro":
                        genai.configure(api_key=api_key)
                        model = genai.GenerativeModel("gemini-2.0-pro-exp-02-05")
                        review_response = model.generate_content(review_prompt)
                        # Extract text from Gemini response object
                        review_text = review_response.text if hasattr(review_response, "text") else str(review_response)
                    elif LLM == "OpenAI":
                        review_text = generate_content(review_prompt)
                    elif LLM == "Code Llama":
                        tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
                        model = AutoModelForCausalLM.from_pretrained(
                            LOCAL_MODEL_PATH, torch_dtype="auto", device_map="auto"
                        )
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                        inputs = tokenizer(review_prompt, return_tensors="pt").to(device)
                        output = model.generate(**inputs, max_length=9999)
                        review_text = tokenizer.decode(output[0], skip_special_tokens=True)
                    else:
                        review_text = "No LLM selected."
                    st.markdown(f"**Review:**\n{review_text}")
                    file_review.append(f"File: {file_path}{' (Part '+str(idx+1)+')' if len(chunks)>1 else ''}\nCode:\n{chunk}\nReview:\n{review_text}\n\n")
                all_reviews.extend(file_review)
            # Provide download option for all review comments (at the end) as MS Word document
            doc_stream = report_agent.generate_word_report(all_reviews)
            st.download_button(
                label="Download Full Code Review (Word)",
                data=doc_stream,
                file_name="code_review.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )
            # Download as .txt file
            review_txt = "\n\n".join(all_reviews)
            st.download_button(
                label="Download Review (.txt)",
                data=review_txt,
                file_name="code_review.txt",
                mime="text/plain"
            )

            st.success("Code review complete!")
        # --- End review workflow ---

        if mode == "Refactor Code":
            submit_approval = st.button("Submit Approval")
            if not coding_review_doc:
                st.warning("No review document uploaded or the document is empty. Please upload a valid review document.")
            else:
                # Regex pattern to extract File, Code, and Review blocks
                pattern = re.compile(
                    r"File:\s*(.*?)\s*Code:\s*(.*?)\s*Review:\s*(.*?)(?=File:|\Z)",
                    re.DOTALL
                )

                # Extract matches
                matches = pattern.findall(coding_review_doc)

                # Structure the extracted data
                extracted_data = []
                for match in matches:
                    fileName = match[0].strip()
                    code_block = match[1].strip()
                    review_comments = match[2].strip()
                    extracted_data.append({
                        "File": fileName,
                        "Code": code_block,
                        "Review": review_comments
                    })

                # Refactor files one by one, showing old and new code side by side, and wait for approval before moving to next
                for entry in extracted_data:
                    file_name = entry["File"]
                    old_code = entry["Code"]
                    review_comments = entry["Review"]
                    if file_path_to_refactor == file_name:
                        st.session_state['file_to_refactor'] = file_name
                        st.session_state['refactored_code'] = refactor_agent.refactor(old_code, review_comments, file_name)
                        refactored_code = st.session_state.get('refactored_code')
                        st.markdown(f"### Refactoring `{file_name}`")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("Old Code")
                            st.code(old_code)
                        with col2:
                            st.subheader("Refactored Code")
                            st.code(refactored_code)

if submit_approval:
    print("Submit Approval button clicked!")  # This prints to the terminal, not Streamlit UI
    print(f"File to refactor: {st.session_state.get('file_to_refactor')}")
    refactored_code = st.session_state.get('refactored_code')
    file_name = st.session_state.get('file_to_refactor')
    try:
        with open(file_name, "w", encoding="utf-8") as f:
            f.write(refactored_code)
        print(f" Refactored code saved to `{file_name}`.")
        st.success(f" Refactored code saved to `{file_name}`.")
    except Exception as e:
        print(f"Error updating file: {e}")
        st.error(f"Error updating file: {e}")
    st.write("Submit Approval button clicked!")  # This prints to the Streamlit UI

# Clear chat history
if clear_chat:
    st.session_state['chat_history'] = []
    st.success("Chat history cleared!")