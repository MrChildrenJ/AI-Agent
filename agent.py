from dotenv import load_dotenv
load_dotenv()

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages

class State(TypedDict): # Inherit from TypedDict (for defining struct and type of dict)
    # Annotated: generic class, a type annotation,
    #            for static type checking and adding metadata for a type
    #            像一個容器,讓你在型別資訊上附加額外的說明或指令
    # message: a field of "State", has a type of list
    # add_messages: reducer func, tell LG how to deal with state update,
    #               also metadata of messages
    messages: Annotated[list, add_messages]


from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="models/gemma-3n-e2b-it",
    temperature=0,      # certainty, 0=most_certain, 2=most_random
    max_tokens=2048,
)

def chatbot(state: State):
    # retrieve state["messages"], e.g. [HumanMessage("你好"), AIMessage("你好!"), HumanMessage("天氣如何?")]
    # llm.invoke(params): call and pass params to llm
    # return a "dict", key is messages, val is [llm.invode(...)]
    # 
    return {"messages": [llm.invoke(state["messages"])]}

graph_builder = StateGraph(State)          
graph_builder.add_node("chatbot", chatbot)  # add chatbot node
graph_builder.set_entry_point("chatbot")
graph_builder.set_finish_point("chatbot")

graph = graph_builder.compile()

"""
1. ("user", user_input) will be transformed to:
  HumanMessage(content=user_input)

2. Every event is a dict:
{
    "chatbot": {
        "messages": [AIMessage(content="你好!有什麼可以幫助你?")]
    }
}

3. Attention: we didn't build a node for the user because user's input
              is external input, not logic inside the graph
"""
while True:
    user_input = input("user: ")
    if user_input.lower() in ["quit", "exit", "q"]:
        print("see ya!")
        break
    # graph.stream(): 不是一次性等待全部完成,而是逐步產生結果
    #                 每當圖中有節點執行完畢,就會產生(yield)一個 event
    for event in graph.stream({"messages": [("user", user_input)]}):
        # value in event.values() is also a dict...
        # in here, it is {"messages": [AIMessage(content="...")]}
        for value in event.values():
            print("AI assistant:", value["messages"][-1].content)