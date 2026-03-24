from typing import Annotated
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langchain_ibm import ChatWatsonx
from langgraph.prebuilt import ToolNode
from langchain.tools import tool
from dotenv import load_dotenv
import json
import os

load_dotenv()

# --- Advisor data ---

ADVISORS = [
    {
        "id": "ADV001",
        "name": "Sarah Mitchell",
        "specialties": ["home", "contents", "landlord"],
        "qualifications": [
            "Tier 1 General Insurance (RG 146)",
            "Certificate IV in Financial Services",
            "Diploma of Insurance Broking",
        ],
        "location": {
            "office": "QBE Insurance - Sydney CBD",
            "address": "Level 27, 8 Chifley Square, Sydney NSW 2000",
            "phone": "+61 2 9375 4444",
        },
        "availability": {
            "Monday": ["9:00am", "11:00am", "2:00pm"],
            "Tuesday": ["10:00am", "3:00pm"],
            "Wednesday": [],
            "Thursday": ["9:00am", "1:00pm", "4:00pm"],
            "Friday": ["10:00am", "11:30am"],
        },
    },
    {
        "id": "ADV002",
        "name": "James Nguyen",
        "specialties": ["car", "home", "contents"],
        "qualifications": [
            "Tier 1 General Insurance (RG 146)",
            "Certificate IV in Financial Services",
            "Advanced Diploma of Financial Planning",
        ],
        "location": {
            "office": "QBE Insurance - Melbourne",
            "address": "Level 9, 181 William Street, Melbourne VIC 3000",
            "phone": "+61 3 9246 1111",
        },
        "availability": {
            "Monday": ["9:30am", "2:00pm"],
            "Tuesday": ["9:00am", "11:00am", "3:30pm"],
            "Wednesday": ["10:00am", "1:00pm"],
            "Thursday": [],
            "Friday": ["9:00am", "2:30pm"],
        },
    },
    {
        "id": "ADV003",
        "name": "Priya Sharma",
        "specialties": ["landlord", "home", "car"],
        "qualifications": [
            "Tier 1 General Insurance (RG 146)",
            "Bachelor of Business (Finance)",
            "Diploma of Insurance Broking",
            "ANZIIF Associate Member",
        ],
        "location": {
            "office": "QBE Insurance - Brisbane",
            "address": "Level 12, 300 Ann Street, Brisbane QLD 4000",
            "phone": "+61 7 3031 8888",
        },
        "availability": {
            "Monday": ["10:00am", "1:00pm"],
            "Tuesday": [],
            "Wednesday": ["9:00am", "11:00am", "2:00pm", "4:00pm"],
            "Thursday": ["9:30am", "3:00pm"],
            "Friday": ["10:00am"],
        },
    },
    {
        "id": "ADV004",
        "name": "Tom Ellison",
        "specialties": ["car", "contents"],
        "qualifications": [
            "Tier 2 General Insurance (RG 146)",
            "Certificate IV in Financial Services",
        ],
        "location": {
            "office": "QBE Insurance - Perth",
            "address": "Level 6, 40 St Georges Terrace, Perth WA 6000",
            "phone": "+61 8 9225 7777",
        },
        "availability": {
            "Monday": ["9:00am", "11:30am", "3:00pm"],
            "Tuesday": ["10:00am", "2:00pm"],
            "Wednesday": ["9:00am", "1:30pm"],
            "Thursday": ["11:00am", "4:00pm"],
            "Friday": [],
        },
    },
]


def _match_advisors(insurance_type: str) -> list:
    term = insurance_type.lower().strip()
    return [a for a in ADVISORS if any(term in s for s in a["specialties"])]


# --- Tools ---

@tool
def find_advisors(insurance_type: str) -> str:
    """Find insurance advisors who specialise in a given type of insurance product.

    Args:
        insurance_type: The type of insurance to find an advisor for.
            Options: car, home, contents, landlord

    Returns:
        A list of matching advisors with their name, ID, office, and specialties.
    """
    matches = _match_advisors(insurance_type)
    if not matches:
        return f"No advisors found specialising in '{insurance_type}' insurance."
    results = []
    for a in matches:
        results.append(
            f"Name: {a['name']} (ID: {a['id']})\n"
            f"Office: {a['location']['office']}\n"
            f"Specialties: {', '.join(a['specialties'])}"
        )
    return "\n\n".join(results)


@tool
def get_advisor_qualifications(advisor_name: str) -> str:
    """Retrieve the professional qualifications for a specific advisor.

    Args:
        advisor_name: The full name of the advisor.

    Returns:
        A list of the advisor's qualifications and certifications.
    """
    match = next((a for a in ADVISORS if a["name"].lower() == advisor_name.lower()), None)
    if not match:
        return f"Advisor '{advisor_name}' not found."
    quals = "\n".join(f"  - {q}" for q in match["qualifications"])
    return f"{match['name']}'s qualifications:\n{quals}"


@tool
def get_advisor_location(advisor_name: str) -> str:
    """Retrieve the office location and contact details for a specific advisor.

    Args:
        advisor_name: The full name of the advisor.

    Returns:
        The advisor's office name, address, and phone number.
    """
    match = next((a for a in ADVISORS if a["name"].lower() == advisor_name.lower()), None)
    if not match:
        return f"Advisor '{advisor_name}' not found."
    loc = match["location"]
    return (
        f"{match['name']} is located at:\n"
        f"  Office: {loc['office']}\n"
        f"  Address: {loc['address']}\n"
        f"  Phone: {loc['phone']}"
    )


@tool
def get_advisor_availability(advisor_name: str) -> str:
    """Retrieve the weekly availability for a specific advisor.

    Args:
        advisor_name: The full name of the advisor.

    Returns:
        The advisor's available appointment slots by day of the week.
    """
    match = next((a for a in ADVISORS if a["name"].lower() == advisor_name.lower()), None)
    if not match:
        return f"Advisor '{advisor_name}' not found."
    lines = []
    for day, slots in match["availability"].items():
        if slots:
            lines.append(f"  {day}: {', '.join(slots)}")
        else:
            lines.append(f"  {day}: Unavailable")
    return f"{match['name']}'s availability:\n" + "\n".join(lines)


tools = [find_advisors, get_advisor_qualifications, get_advisor_location, get_advisor_availability]
tool_node = ToolNode(tools)

llm = ChatWatsonx(
    model_id="openai/gpt-oss-120b",
    url="https://us-south.ml.cloud.ibm.com",
    apikey="Your API Key",
    project_id="Your Project Id",
    params={"max_tokens": 5000},
)

llmwithtools = llm.bind_tools(tools)


class State(dict):
    messages: Annotated[list, add_messages]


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
