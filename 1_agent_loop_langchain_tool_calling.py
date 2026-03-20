from http.client import responses
from itertools import product
from pyexpat.errors import messages

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

load_dotenv()
MAX_ITERATIONS = 10
MODEL='qwen3:1.7b'

@tool
def get_product_price(product: str) -> float:
    """Look up the price of the given product in catalog"""
    print(f" Executing Product price for: {product}")
    prices = {"laptop": 1599.99, "headphones": 599.98, "keyboard": 399.99}
    return prices.get(product)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply the given price to the given discount tier and return the final price
    Available tiers: bronze, silver, gold"""
    print(f" Executing Discount for: {discount_tier}")
    discount_percentage={"bronze": 5, "silver": 10, "gold": 15}
    discount=discount_percentage.get(discount_tier, 0)
    return round(price * (1-discount/100), 2)

# @tarceable is used to add LangSmitch tracing to a function
@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools=[get_product_price, apply_discount]
    tools_dict= {t.name: t for t in tools}
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0) #LangChain's way of initializing any AI model
    llm_with_tools=llm.bind_tools(tools) #- Takes your plain `llm` and **attaches the tools to it**, Now the AI knows it **can call** `get_product_price` and `apply_discount`. Without this the AI can only talk — it can't actually execute your functions
    print(f"Question: {question}")
    print("=" * 60)
    messages=[SystemMessage(
        content=(
            "You are a helpful shopping assistant. "
            "You have access to a product catalog tool "
            "and a discount tool.\n\n"
            "STRICT RULES — you must follow these exactly:\n"
            "1. NEVER guess or assume any product price. "
            "You MUST call get_product_price first to get the real price.\n"
            "2. Only call apply_discount AFTER you have received "
            "a price from get_product_price. Pass the exact price "
            "returned by get_product_price — do NOT pass a made-up number.\n"
            "3. NEVER calculate discounts yourself using math. "
            "Always use the apply_discount tool.\n"
            "4. If the user does not specify a discount tier, "
            "ask them which tier to use — do NOT assume one."
        )
    ),
    HumanMessage(content=(question)),
]
    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"Iteration: {iteration}")
        print(f"messages: {messages}")
        ai_message=llm_with_tools.invoke(messages)
        tool_calls= ai_message.tool_calls
        print(f"tool_calls: {tool_calls}")
        print(f"ai_message: {ai_message}")

        #if no tool call, this is the answer
        if not tool_calls:
            print(f"Final answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call — force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args",{})
        tool_call_id = tool_call.get("id")

        print(f" Tool selected {tool_name} with args: {tool_args}")
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} has not been found")

        observation = tool_to_use.invoke(tool_args)
        print(f"Observation: {observation}")
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print(" Error: Max iterations exceeded")
    return None



if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    run_agent("What is the price of laptop after applying gold discount?")