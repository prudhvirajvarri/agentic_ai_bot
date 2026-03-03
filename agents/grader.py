from pydantic import BaseModel, Field
from core.llm import get_llm
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

# 1. Define the Pydantic Data Model
class Grade(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

# 2. Build the Grader Chain
# Initialize a strict LLM
llm = get_llm(temperature=0)

# Bind the Pydantic model to force strictly formatted JSON output
structured_llm_grader = llm.with_structured_output(Grade)

# Create the system prompt
system = """You are a grader assessing relevance of a retrieved document to a user question. 
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. 
It does not need to be a stringent test. The goal is to filter out erroneous retrievals. 
Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

# Combine the prompt and the structured LLM
grader_chain = grade_prompt | structured_llm_grader

if __name__ == "__main__":
    print("Testing the Document Grader...")
    
    # Test 1 (Should be "yes")
    query_1 = "Who is the CEO?"
    doc_1 = "The CEO of Apple is Tim Cook."
    
    print(f"\nTest 1 - Query: '{query_1}' | Doc: '{doc_1}'")
    result_1 = grader_chain.invoke({"question": query_1, "document": doc_1})
    print(f"Result: {result_1.binary_score} (Expected: yes)")

    # Test 2 (Should be "no")
    query_2 = "What is the Nexus override code?"
    doc_2 = "I like to eat pizza on Fridays."
    
    print(f"\nTest 2 - Query: '{query_2}' | Doc: '{doc_2}'")
    result_2 = grader_chain.invoke({"question": query_2, "document": doc_2})
    print(f"Result: {result_2.binary_score} (Expected: no)")
