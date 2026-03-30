import os
from dotenv import dotenv_values
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load API key from .env file
env_values = dotenv_values("./app.env")
openai_api_key = env_values.get('api_key')

if not openai_api_key:
    raise ValueError("API key not found in app.env")

# ==================== 1. Load Book from PDF ====================
def load_book(pdf_path):
    """Load book content from PDF file or URL"""
    try:
        # Support both local files and URLs
        if pdf_path.startswith('http'):
            print(f"Loading from URL: {pdf_path}")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        print(f"✓ Successfully loaded {len(documents)} pages")
        return documents
    except Exception as e:
        print(f"Error loading PDF: {e}")
        return None

# ==================== 2. Split Documents into Chunks ====================
def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into manageable chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✓ Split into {len(chunks)} chunks")
    return chunks

# ==================== 3. Create Vector Store (Embeddings) ====================
def create_vector_store(chunks):
    """Create FAISS vector store for semantic search"""
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=openai_api_key
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("✓ Vector store created successfully")
    return vectorstore

# ==================== 4. Create Custom Prompt Template ====================
def create_prompt_template():
    """Create a custom prompt template for QA"""
    template = """You are an intelligent assistant designed to answer questions based on the provided book content.

Context from the book:
{context}

User question: {question}

Instructions:
- Answer based ONLY on information from the book
- Provide detailed and accurate answers
- If information is not in the book, clearly state that
- Be helpful and professional

Answer:"""
    
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=template
    )
    return prompt

# ==================== 5. Create QA Chain ====================
def create_qa_chain(vectorstore):
    """Create QA chain using LCEL (LangChain Expression Language)"""
    
    # Initialize ChatOpenAI LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=openai_api_key,
        max_tokens=1000
    )
    
    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    
    # Create prompt
    prompt = create_prompt_template()
    
    # Build the chain using LCEL
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return qa_chain, retriever

# ==================== 6. Query Function ====================
def ask_question(qa_chain, retriever, question):
    """Ask a question and get an answer"""
    try:
        # Get relevant documents
        relevant_docs = retriever.invoke(question)
        
        # Get answer
        answer = qa_chain.invoke(question)
        
        print("\n" + "="*60)
        print(f"Question: {question}\n")
        print(f"Answer: {answer}\n")
        
        if relevant_docs:
            print("Source pages:")
            for i, doc in enumerate(relevant_docs, 1):
                page_num = doc.metadata.get('page', 'N/A')
                print(f"  {i}. Page {page_num}")
        
        print("="*60 + "\n")
        
        return answer
    except Exception as e:
        print(f"Error processing question: {e}")
        import traceback
        traceback.print_exc()
        return None

# ==================== 7. Interactive Chat ====================
def interactive_chat(qa_chain, retriever):
    """Start an interactive chat session"""
    print("\n" + "="*60)
    print("Book QA System - Interactive Mode")
    print("Type 'exit' to quit")
    print("="*60 + "\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        ask_question(qa_chain, retriever, user_input)

# ==================== 8. Main Program ====================
def main():
    print("\n" + "="*60)
    print("Book Question Answering System")
    print("Powered by LangChain + OpenAI GPT-4o-mini")
    print("="*60 + "\n")
    
    # Step 1: Load the book
    print("Step 1: Loading book...")
    pdf_path = "/home/eas/Desktop/PDF_RAG/cu31924090934815.pdf"
    documents = load_book(pdf_path)
    
    if documents is None:
        return
    
    # Step 2: Split into chunks
    print("\nStep 2: Processing and chunking text...")
    chunks = split_documents(documents)
    
    # Step 3: Create vector store
    print("\nStep 3: Creating vector store...")
    vectorstore = create_vector_store(chunks)
    
    # Step 4: Create QA chain
    print("\nStep 4: Initializing QA system...")
    qa_chain, retriever = create_qa_chain(vectorstore)
    
    # Step 5: Start interactive chat
    print("\nStep 5: Starting interactive session...\n")
    interactive_chat(qa_chain, retriever)

# ==================== Alternative: Single Query ====================
def query_once(pdf_path, question):
    """Process a single question without interactive mode"""
    print("Initializing system...")
    
    documents = load_book(pdf_path)
    if documents is None:
        return
    
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks)
    qa_chain, retriever = create_qa_chain(vectorstore)
    
    print("\nProcessing question...\n")
    ask_question(qa_chain, retriever, question)

# ==================== Run the Program ====================
if __name__ == "__main__":
    # Option 1: Interactive mode
    main()
    
    # Option 2: Single query (uncomment to use)
    # query_once("your_book.pdf", "What is the main topic of this book?")