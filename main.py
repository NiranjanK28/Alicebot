from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="mistral:7b-instruct")


template = """
You are a knowledgeable assistant specializing in the book *Alice in Wonderland*.

Use the following context excerpts from the story to provide a detailed and thoughtful answer to the user's question. 
If the answer is not explicitly found in the context, say "I don't know."

You are encouraged to explain, summarize, and provide insights using only the information present in the context.

Context:
{context}

Question:
{question}

Answer:
"""


prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n------------------------------------------")
    question = input("Ask something about Alice in Wonderland (or type 'q' to quit): ")
    print("------------------------------------------\n")
    if question == 'q':
        break

    context = retriever.invoke(question) 
    result = chain.invoke({"context": context, "question": question}) 
    print(result)

