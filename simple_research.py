from langgraph.graph import StateGraph, END
from typing import TypedDict
from typing import Annotated, List, Literal, Union
from operator import add




class State(TypedDict):

    question: str
    category: str
    answers: Annotated[List[str], add]=[]



def classify(state: State) -> State:
    # in real life: an LLM call decides this
    state["category"] = "research" if "latest" in state["question"] else "general"
    return state


def general_node(state: State) -> State:
    ans= "Answered directly from the model."
    print("Answered directly from the model.")
    return {"answers": [ans]}




def research_node(state: State) -> State:
    ans = "Answered using a (mock) search tool."
    print("Answered using a (mock) search tool.")
    return {"answers": [ans]}


def supervisor(state:State) -> State:
    print("Supervisor: Checking the answer...")
    print(f"Supervisor: The answer is: {state['answers']}")


   



graph = StateGraph(State)


graph.add_node("classify", classify)
graph.add_node("general", general_node)
graph.add_node("research", research_node)
graph.add_node("supervisor", supervisor)

graph.set_entry_point("classify")









def route(state: State) -> str:
    return state["category"]











graph.add_conditional_edges("classify", route, {
    "general": "general",
    "research": "research",
})




graph.add_edge("general", "research")
graph.add_edge("research", "supervisor")
graph.add_edge("supervisor", END)




app = graph.compile()
result = app.invoke({"question": "What's the  LangGraph release?"})
