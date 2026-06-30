import os
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.5,
    max_new_tokens=200,
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template='Generate 5 facts about {topic}',
    input_variables=['topic']
)
 
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic':'Virat Kohli'})

print(result)

chain.get_graph().print_ascii()