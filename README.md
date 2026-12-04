# RAG Streamlit App: Chat with Your PDFs

A Retrieval-Augmented Generation (RAG) app that answers questions about a folder of PDF documents. It retrieves the most relevant passages with FAISS and generates the answer with Llama 3.1 running on Groq. The interface is built with Streamlit.

## How It Works

```mermaid
flowchart LR
    A[PDFs in research_papers/] --> B[Text splitter<br/>1000 chars, 200 overlap]
    B --> C[HuggingFace embeddings<br/>all-MiniLM-L6-v2]
    C --> D[(FAISS vector store)]
    E[User question] --> F[Retriever]
    D --> F
    F --> G[Prompt + retrieved chunks]
    G --> H[Llama 3.1 8B via Groq]
    H --> I[Answer in Streamlit]
```

1. PDFs in the `research_papers/` folder are loaded and split into overlapping chunks.
2. Each chunk is converted to an embedding and stored in a FAISS index.
3. For each question, the retriever finds the most relevant chunks.
4. The chunks and the question go into a prompt, and the LLM writes the answer.

## Features

- Question answering over your own PDF collection
- Retrieved context chunks shown in an expandable section, so you can check the sources
- Response time displayed for each query
- Embeddings cached per session, so they are built only once

## Tech Stack

| Component | Tool |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain |
| LLM | Llama 3.1 8B Instant via Groq (`llama-3.1-8b-instant`) |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | FAISS |
| Document loading | `PyPDFDirectoryLoader` |

## Setup

1. **Clone the repo and install dependencies**

   ```bash
   git clone https://github.com/amitthombe/rag-streamlit-app.git
   cd rag-streamlit-app
   pip install -r requirements.txt
   ```

2. **Add your documents.** Create a folder named `research_papers` in the project root and put your PDF files in it.

3. **Add your Groq API key.** Get a free key from [console.groq.com](https://console.groq.com) and create a `.env` file in the project root:

   ```
   GROQ_API_KEY=your_key_here
   ```

   `.env` is listed in `.gitignore`, so your key is not committed.

4. **Run the app**

   ```bash
   streamlit run app.py
   ```

## Project Structure

```
.
├── app.py              # Streamlit app and RAG pipeline
├── requirements.txt    # Python dependencies
├── research_papers/    # your PDFs (create this folder)
├── .env                # your Groq API key (not committed)
└── README.md
```

## Limitations

- Documents are read from the `research_papers/` folder. The app has no upload widget yet.
- PDFs are re-read and re-split each time the page reruns.
- The prompt allows the model to expand beyond the retrieved context, so answers may include information that is not in your documents.

## Future Improvements

- Add a PDF upload widget in the sidebar
- Persist the FAISS index to disk to avoid re-embedding
- Restrict answers to the retrieved context and add source citations (file name and page)
- Add chat history for follow-up questions

## Author

Amit Thombe | [GitHub](https://github.com/amitthombe)
