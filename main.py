from dotenv import load_dotenv
import os

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

tavily = TavilyClient()

#The description below basically helps LLM to decide if it wants to choose this tool or not
# @tool is used to make tool from a function
@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query (str): The query to search for
    Returns:
        The search result
    """
    print (f"Searching for {query}")
    return tavily.search(query=query)

llm=ChatOpenAI(model="gpt-5") #Cerated an instance of LLM
tools=[search] # List of tools that will be used by agent
agent=create_agent(model=llm, tools=tools) #Created agent

def main():
    print("Hello from langchain-course!")
    result=agent.invoke({"messages":HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details")}) #Message contains the list of messages for Agent
    print(result)

if __name__ == "__main__":
    main()
