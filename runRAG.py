from pinecone import Pinecone
from dotenv import load_dotenv
import os
import os
from google import genai
from google.genai import types
import time
from cerebras.cloud.sdk import Cerebras


load_dotenv()

pc = Pinecone(api_key=os.getenv('PINECONE_API'))
client = Cerebras(
    api_key=os.getenv("CEREBRAS_API")
)

def search(hostURL, indexName, query):
    index = pc.Index(host=hostURL)
    dense_index = pc.Index(indexName)

    results = dense_index.search(
        namespace="namespace1",
        query={
            "top_k": 5,
            "inputs": {
                'text': query
            }
        }
    )

    text_results = []
    for hit in results['result']['hits']:
        text_results.append(hit['fields']['chunk_text'])
    
    return " ".join(text_results)




# Initialize messages array with system message
messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. After every prompt you will recive questions and below you will provide a context that is relevant to the question. \
        Use the context to provide a direct and complete answer to the user's question."
    }
]

# Continuous chat loop
while True:
    # Get user input
    user_input = input("\nYou: ")
    
    # Exit condition
    if user_input.lower() in ['quit', 'exit', 'bye']:
        print("Goodbye!")
        break
    

    RAGresult = search(os.getenv('PINECONE_URL_HOST'), "documents", user_input)

    final_input = f"""{user_input} \n\n Context: {RAGresult}"""

    print("RAG RESULTS_________________________________")
    print(final_input)

    # Add user message to messages array
    messages.append({
        "role": "user",
        "content": final_input
    })
    
    # Get streaming response from API
    stream = client.chat.completions.create(
        messages=messages,
        model="llama-3.3-70b",
        stream=True,
        max_completion_tokens=2048,
        temperature=0.2,
        top_p=1
    )
    
    # Print and collect assistant response
    print("\nAssistant: ", end="")
    assistant_response = ""
    for chunk in stream:
        content = chunk.choices[0].delta.content or ""
        print(content, end="")
        assistant_response += content
    
    # Add assistant response to messages array
    messages.append({
        "role": "assistant",
        "content": assistant_response
    })
    print()  # New line after response