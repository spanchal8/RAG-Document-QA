"""
RAG Pipeline using LangGraph
This is the core of the project. LangGraph defines the retrieval-augmented
generation workflow as a stateful graph with distinct nodes:

    Query -> Retrieve -> Grade Documents -> Generate Answer -> Check Hallucination -> Done

Each node is a function that transforms the state.
Edges define the flow between nodes (including conditional routing).

Why LangGraph over a simple chain?
- Explicit control flow (you can see exactly what happens at each step)
- Conditional edges (route based on document relevance, hallucination checks)
- State management (each node reads/writes to a shared TypedDict)
- Easy to extend (add nodes for query rewriting, web search fallback, etc.)
"""

import os
from typing import List, TypedDict
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

load_dotenv()


# State definition: this is what flows through the graph
class RAGState(TypedDict):
    question: str           # User's original question
    documents: List[Document]  # Retrieved chunks from FAISS
    generation: str         # LLM's final answer
    relevance: str          # Are retrieved docs relevant? "yes" or "no"


def get_llm():
    """
    Initialize the LLM. Supports both OpenAI (cloud) and HuggingFace (local).
    The USE_LOCAL_MODEL env var controls which one is used.
    """
    use_local = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"

    if use_local:
        from langchain_community.llms import HuggingFacePipeline
        from transformers import pipeline

        # Use a small model that runs on CPU
        pipe = pipeline(
            "text-generation",
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            max_new_tokens=512,
            temperature=0.3,
        )
        return HuggingFacePipeline(pipeline=pipe)
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def build_rag_graph(vector_store):
    """
    Construct the LangGraph RAG pipeline.

    Graph structure:
    [retrieve] -> [grade_documents] -> [generate] -> [check_hallucination] -> END
                         |                                    |
                         v (if irrelevant)                    v (if hallucinated)
                    [transform_query] -> [retrieve]      [generate] (retry)
    """
    llm = get_llm()

    # Node 1: Retrieve relevant documents from FAISS
    def retrieve(state: RAGState) -> RAGState:
        """
        Semantic search: embed the question, find top-K similar chunks.
        k=4 means we retrieve the 4 most relevant chunks.
        """
        question = state["question"]
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        documents = retriever.invoke(question)
        return {"documents": documents, "question": question}

    # Node 2: Grade whether retrieved documents are actually relevant
    def grade_documents(state: RAGState) -> RAGState:
        """
        Check if retrieved chunks are relevant to the question.
        Uses the LLM as a judge to filter out noise.
        This prevents the generator from being misled by irrelevant context.
        """
        grading_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a relevance grader. Given a user question and a "
                       "retrieved document, determine if the document contains "
                       "information relevant to answering the question. "
                       "Respond with only 'yes' or 'no'."),
            ("human", "Question: {question}\n\nDocument: {document}")
        ])

        grading_chain = grading_prompt | llm | StrOutputParser()

        relevant_docs = []
        for doc in state["documents"]:
            result = grading_chain.invoke({
                "question": state["question"],
                "document": doc.page_content
            })
            if "yes" in result.lower():
                relevant_docs.append(doc)

        relevance = "yes" if relevant_docs else "no"
        return {
            "documents": relevant_docs,
            "question": state["question"],
            "relevance": relevance
        }

    # Node 3: Generate answer using retrieved context
    def generate(state: RAGState) -> RAGState:
        """
        The core RAG step: feed retrieved documents as context to the LLM
        along with the question. The LLM generates an answer grounded
        in the provided context rather than its training data.
        """
        generation_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers questions "
                       "based on the provided context. Use ONLY the context "
                       "below to answer. If the context doesn't contain the "
                       "answer, say 'I don't have enough information to answer "
                       "this based on the provided documents.'\n\n"
                       "Context:\n{context}"),
            ("human", "{question}")
        ])

        # Combine all retrieved chunks into a single context string
        context = "\n\n".join(doc.page_content for doc in state["documents"])

        gen_chain = generation_prompt | llm | StrOutputParser()
        generation = gen_chain.invoke({
            "context": context,
            "question": state["question"]
        })

        return {
            "documents": state["documents"],
            "question": state["question"],
            "generation": generation
        }

    # Node 4: Check if the answer is grounded in the documents (hallucination check)
    def check_hallucination(state: RAGState) -> RAGState:
        """
        Verify the generated answer is actually supported by the retrieved docs.
        This is a safeguard against LLM hallucination where the model
        makes up facts not present in the context.
        """
        hallucination_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a hallucination checker. Given a set of source "
                       "documents and a generated answer, determine if the answer "
                       "is fully supported by the documents. "
                       "Respond with only 'supported' or 'not_supported'."),
            ("human", "Documents: {documents}\n\nAnswer: {generation}")
        ])

        check_chain = hallucination_prompt | llm | StrOutputParser()
        docs_text = "\n".join(doc.page_content for doc in state["documents"])

        result = check_chain.invoke({
            "documents": docs_text,
            "generation": state["generation"]
        })

        # If hallucinated, we could loop back to generate, but for simplicity
        # we just flag it in the output
        if "not_supported" in result.lower():
            state["generation"] += ("\n\n[Note: This answer may not be fully "
                                    "supported by the source documents.]")

        return state

    # Node 5: Transform query if documents were irrelevant
    def transform_query(state: RAGState) -> RAGState:
        """
        If no relevant documents were found, rewrite the query to be
        more specific or use different terminology. This gives retrieval
        a second chance before falling back to 'no information found'.
        """
        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a query rewriter. Given a question that didn't "
                       "retrieve relevant results, rewrite it to be more specific "
                       "or use alternative phrasing. Return ONLY the rewritten query."),
            ("human", "Original question: {question}")
        ])

        rewrite_chain = rewrite_prompt | llm | StrOutputParser()
        new_question = rewrite_chain.invoke({"question": state["question"]})

        return {"question": new_question, "documents": [], "relevance": ""}

    # Conditional edge: route based on document relevance
    def decide_after_grading(state: RAGState) -> str:
        if state.get("relevance") == "yes":
            return "generate"
        else:
            return "transform_query"

    # Build the graph
    workflow = StateGraph(RAGState)

    # Add nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("check_hallucination", check_hallucination)
    workflow.add_node("transform_query", transform_query)

    # Define edges
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    # Conditional: if docs are relevant -> generate, else -> rewrite query
    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "generate": "generate",
            "transform_query": "transform_query"
        }
    )

    # After query transform, try retrieval again
    workflow.add_edge("transform_query", "retrieve")

    # After generation, check for hallucination
    workflow.add_edge("generate", "check_hallucination")
    workflow.add_edge("check_hallucination", END)

    # Compile the graph into a runnable
    app = workflow.compile()
    return app


def query_rag(app, question: str) -> dict:
    """
    Run a question through the RAG pipeline.
    Returns the answer and source documents used.
    """
    result = app.invoke({"question": question})

    sources = []
    for doc in result.get("documents", []):
        sources.append({
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "content_preview": doc.page_content[:200] + "..."
        })

    return {
        "question": question,
        "answer": result.get("generation", "No answer generated."),
        "sources": sources,
        "num_sources": len(sources)
    }
