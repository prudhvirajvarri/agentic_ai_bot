from typing import List, TypedDict
from langchain_qdrant import QdrantVectorStore
from core.llm import get_llm
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from core.logger import logger

from core.config import settings
from memory.vector_store import get_embeddings
from agents.grader import grader_chain
from tenacity import retry, wait_exponential, stop_after_attempt

# 1. Define the State
class GraphState(TypedDict):
    """Represents the state of our graph."""
    question: str
    generation: str
    documents: List[str]

# 2. Re-initialize the Retriever
embeddings = get_embeddings()
qdrant = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name=settings.COLLECTION_NAME,
    url=settings.QDRANT_URL,
)
retriever = qdrant.as_retriever(search_kwargs={"k": 2})

# Initialize the Generator LLM
llm = get_llm(temperature=0)

# 3. Write the Node Functions

def retrieve(state: GraphState):
    """
    Retrieve documents from vector store
    """
    question = state["question"]
    logger.info("crag_retrieve_start", question=question)
    
    # Retrieval
    docs = retriever.invoke(question)
    doc_texts = [doc.page_content for doc in docs]
    
    return {"documents": doc_texts, "question": question}


def grade_documents(state: GraphState):
    """
    Determines whether the retrieved documents are relevant to the question.
    """
    question = state["question"]
    documents = state["documents"]
    logger.info("crag_grade_start", doc_count=len(documents))
    
    # Score each doc
    filtered_docs = []
    for d in documents:
        score = grader_invoke_with_retry(question, d)
        grade = score.binary_score
        
        # Document relevant
        if grade == "yes":
            logger.info("crag_grade_relevant")
            filtered_docs.append(d)
        # Document not relevant
        else:
            logger.info("crag_grade_not_relevant")
            continue
            
    return {"documents": filtered_docs, "question": question}


@retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
def grader_invoke_with_retry(question: str, document: str):
    """Helper to wrap grader LLM invoke with tenacity retry."""
    return grader_chain.invoke({"question": question, "document": document})

def generate(state: GraphState):
    """
    Generate answer using RAG on retrieved documents
    """
    question = state["question"]
    documents = state["documents"]
    logger.info("crag_generate_start")
    
    # Prompt for Generation
    prompt = PromptTemplate(
        template="""You are an assistant for question-answering tasks.
        Use the following pieces of retrieved context to answer the question.
        If you don't know the answer, just say that you don't know.
        Use three sentences maximum and keep the answer concise.
        Question: {question} 
        Context: {context} 
        Answer: """,
        input_variables=["question", "context"],
    )
    
    # RAG Chain
    rag_chain = prompt | llm | StrOutputParser()
    
    # Combine documents into a single context string
    context_str = "\n\n".join(documents)
    
    # Generation
    generation = generate_invoke_with_retry(rag_chain, context_str, question)
    
    return {"documents": documents, "question": question, "generation": generation}

@retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
def generate_invoke_with_retry(chain, context: str, question: str):
    """Helper to wrap generator LLM invoke with tenacity retry."""
    return chain.invoke({"context": context, "question": question})


def rewrite(state: GraphState):
    """
    Transform the query to produce a better question.
    """
    question = state["question"]
    documents = state["documents"]
    logger.info("crag_rewrite_start", original_question=question)

    # Re-write question
    msg = [
        ("system", "You a question re-writer that converts an input user question to a better version that is optimized for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."),
        ("human", "Here is the initial question: \n\n {question} \n Formulate an improved question."),
    ]
    rewrite_prompt = ChatPromptTemplate.from_messages(msg)
    question_rewriter = rewrite_prompt | llm | StrOutputParser()
    better_question = rewrite_invoke_with_retry(question_rewriter, question)
    
    return {"documents": documents, "question": better_question}

@retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
def rewrite_invoke_with_retry(chain, question: str):
    """Helper to wrap rewrite LLM invoke with tenacity retry."""
    return chain.invoke({"question": question})

# 4. Write the Routing Logic
def decide_to_generate(state: GraphState):
    """
    Determines whether to generate an answer, or re-generate a question.
    """
    filtered_documents = state["documents"]
    logger.info("crag_assess_graded_documents", doc_count=len(filtered_documents))
    
    if not filtered_documents:
        # All documents have been filtered check_relevance
        # We will re-generate a new query
        logger.info("crag_decision_rewrite")
        return "rewrite"
    else:
        # We have relevant documents, so generate answer
        logger.info("crag_decision_generate")
        return "generate"

# 5. Build and Compile the Graph
from langgraph.graph import StateGraph, START, END

workflow = StateGraph(GraphState)

# Add nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rewrite", rewrite)
workflow.add_node("generate", generate)

# Define standard edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")

# Define conditional edges
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "rewrite": "rewrite",
        "generate": "generate",
    },
)

# Close loops
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", END)

# Compile
app = workflow.compile()

# 6. Importable Wrapper Function
def run_crag(query: str) -> str:
    """Runs the full CRAG pipeline and returns the final generated answer."""
    result = app.invoke({"question": query})
    return result.get("generation", "No answer found.")

if __name__ == "__main__":
    print("\nStarting Corrective RAG Agent Test...")
    # Use a semi-ambiguous query to see if it forces a rewrite, or a specific one to see it flow through
    inputs = {"question": "What is the secret code for the thing with the pizza?"}
    
    print("\n=========================================")
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"Finished Node: '{key}'")
            print("=========================================")
    
    print("\n[Final Answer]:")
    print(value["generation"] if "generation" in value else "No answer generated.")
