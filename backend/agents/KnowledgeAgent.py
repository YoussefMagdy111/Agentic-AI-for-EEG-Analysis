

from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


class KnowledgeAgent:
    def __init__(self, persist_dir: str = "eeg_knowledge_db"):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vstore     = Chroma(persist_directory=persist_dir, embedding_function=self.embeddings)
        self.retriever  = self.vstore.as_retriever(search_kwargs={"k": 3})
        self.llm        = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), groq_api_key=api_key)
        self.prompt     = ChatPromptTemplate.from_messages([
            ("system", "You are a specialized neuroscience assistant. Use the following EEG research evidence to provide expert analysis.\n\nContext: {context}"),
            ("human", "{input}"),
        ])
        self.document_chain = create_stuff_documents_chain(self.llm, self.prompt)
        self.qa_chain       = create_retrieval_chain(self.retriever, self.document_chain)

    def enrich_analysis(self, eeg_summary: dict) -> str:
        query = (f"Provide neuroscience research evidence related to EEG readings with "
                 f"approximately {eeg_summary['peaks_detected']} peaks and mean activity "
                 f"{eeg_summary['mean_activity']}. Focus on what such patterns typically indicate.")
        return self.qa_chain.invoke({"input": query})["answer"]
