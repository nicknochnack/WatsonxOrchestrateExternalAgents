from typing import Annotated
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langchain_ibm import ChatWatsonx
from langgraph.prebuilt import ToolNode
from langchain.tools import tool
from dotenv import load_dotenv
import os

load_dotenv()

MOCK_DOCS = {
    "car": (
        "[Source: QBE Comprehensive Car Insurance PDS]\n"
        "Section 3 - What we cover: Your vehicle is covered for accidental loss or damage, "
        "fire, theft, and third-party property damage up to $20,000,000. "
        "An excess of $695 applies for drivers under 25. "
        "Agreed or market value options are available at policy inception."
    ),
    "home": (
        "[Source: QBE Home Insurance PDS]\n"
        "Section 4 - Building cover: We cover the cost to repair or rebuild your home "
        "following insured events including storm, fire, flood (optional), and malicious damage. "
        "Automatic cover includes up to $20,000 for removal of debris and architect fees."
    ),
    "contents": (
        "[Source: QBE Contents Insurance PDS]\n"
        "Section 5 - Contents cover: Portable and in-home contents are covered for theft, "
        "accidental damage, and insured events. High-value items over $2,500 must be listed "
        "separately. New-for-old replacement applies for items under 5 years old."
    ),
    "landlord": (
        "[Source: QBE Landlord Insurance PDS]\n"
        "Section 6 - Landlord cover: Covers loss of rental income up to 52 weeks if the "
        "property becomes uninhabitable due to an insured event. Tenant default cover is "
        "available as an optional add-on. Legal liability cover of $20,000,000 is included."
    ),
}

def _mock_search(query: str) -> str:
    query_lower = query.lower()
    for keyword, content in MOCK_DOCS.items():
        if keyword in query_lower:
            return content
    return (
        "[Source: QBE General PDS]\n"
        "QBE insurance products include comprehensive car, home building, contents, and "
        "landlord insurance. All policies include 24/7 claims support and a cooling-off "
        "period of 21 days from the date of purchase."
    )


class State(dict):
    messages: Annotated[list, add_messages]


@tool
def search_product_docs(query: str) -> str:
    """Search QBE insurance Product Disclosure Statements (PDS) covering car, home,
    contents, and landlord insurance. Use this tool to answer questions about policy
    coverage, exclusions, premiums, claims, and conditions.

    Args:
        query: The question or topic to look up in the product documents.

    Returns:
        Relevant excerpts from the product disclosure statements.
    """
    return _mock_search(query)

tools = [search_product_docs]
tool_node = ToolNode(tools)

llm = ChatWatsonx(
    model_id="openai/gpt-oss-120b",
    url="https://us-south.ml.cloud.ibm.com",
    apikey="Your API Key",
    project_id="Your Project Id",
    params={"max_tokens": 5000},
)

llmwithtools = llm.bind_tools(tools)

def chatbot(state: State):
    return {"messages": [llmwithtools.invoke(state["messages"])]}

def router(state: State):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    else:
        return END

def get_agent(config):
    graph_builder = StateGraph(State)
    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_node("tools", tool_node)
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("tools", "chatbot")
    graph_builder.add_conditional_edges("chatbot", router)
    return graph_builder


if __name__ == "__main__":
    from colorama import Fore
    agent = get_agent("abc123").compile()
    while True:
        prompt = input("🤖 Pass your prompt here: ")
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
        print(Fore.LIGHTYELLOW_EX + result["messages"][-1].content + Fore.RESET)
