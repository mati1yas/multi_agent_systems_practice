import os
from typing import Annotated, List, Literal, Union
from operator import add

from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
import pyjokes

from grok_model import GrokModel

# --- Configuration ---
# Change JOKE_SOURCE to "llm" to use Groq instead of pyjokes.
# Can also be set via environment variable: JOKE_SOURCE=llm python main.py
JOKE_SOURCE: Literal["pyjokes", "llm"] = os.environ.get("JOKE_SOURCE", "pyjokes")  # type: ignore
MAX_LLM_RETRIES = 3


# --- State ---
class Joke(BaseModel):
    text: str
    category: str


class JokeState(BaseModel):
    jokes: Annotated[List[Joke], add] = []
    jokes_choice: Literal["n", "c", "l", "q"] = "n"
    category: str = "neutral"
    language: str = "en"
    last_joke: Union[Joke, None] = None
    approved: bool = False
    retried_times: int = 0


# --- Shared nodes ---
def show_menu(state: JokeState) -> dict:
    user_input = input("[n] Next  [c] Category  [l] Language  [q] Quit\n> ").strip().lower()
    # Reset LLM retry state on each menu visit
    return {"jokes_choice": user_input, "retried_times": 0, "approved": False}


def update_category(state: JokeState) -> dict:
    categories = ["neutral", "chuck", "all"]
    selection = int(input("Select category [0=neutral, 1=chuck, 2=all]: ").strip())
    return {"category": categories[selection]}


def change_language(state: JokeState) -> dict:
    languages = ["en", "es", "de", "fr"]
    selection = int(input("Select language [0=en, 1=es, 2=de, 3=fr]: ").strip())
    return {"language": languages[selection]}


def exit_bot(state: JokeState) -> dict:
    print("Goodbye!")
    return {}


# --- pyjokes mode ---
def fetch_joke(state: JokeState) -> dict:
    joke_text = pyjokes.get_joke(language=state.language, category=state.category)
    joke = Joke(text=joke_text, category=state.category)
    print(f"\n{joke.text}\n")
    return {"jokes": [joke]}


# --- LLM mode ---
def generate_llm_joke(state: JokeState) -> dict:
    print(f"Generating joke... (attempt {state.retried_times + 1}/{MAX_LLM_RETRIES})")
    history = "; ".join(j.text[:10] for j in state.jokes[-3:]) or "none"
    result = GrokModel().generate_response(
        f"Tell me a unique joke in {state.language} language, category: {state.category}. "
        f"Just the joke text, no preamble or explanation."
        f"Already told: {history}"
    )
    joke = Joke(text=result.text.strip(), category=state.category)
    return {"last_joke": joke, "retried_times": state.retried_times + 1,"jokes": state.jokes + [joke]}


def evaluate_joke(state: JokeState) -> dict:
    history = "; ".join(j.text[:80] for j in state.jokes) or "none"
    print(state.last_joke)
   
    result = GrokModel().generate_response(
        f"Is the last joke worth showing based on the unique criterian? Reply only 'true' or 'false'.\n"
        f"the Newly Generated Joke: {state.last_joke.text}\n"
        f"Category: {state.category}\n"
        f"Already told: {history}"
    )
    approved = result.text.strip().lower() == "true"
    if approved:
        print(f"\n{state.last_joke.text}\n")
        return {"approved": True, "jokes": state.jokes + [state.last_joke], "retried_times": 0}
    return {"approved": False}


# --- Routing ---
def route_menu(state: JokeState) -> str:
    if state.jokes_choice == "n":
        return "fetch_joke" if JOKE_SOURCE == "llm" else "generate_llm_joke"
    if state.jokes_choice == "c":
        return "update_category"
    if state.jokes_choice == "l":
        return "change_language"
    return "exit_bot"


def route_after_evaluate(state: JokeState) -> str:
    if state.approved:
        return "show_menu"
    if state.retried_times < MAX_LLM_RETRIES:
        return "generate_llm_joke"
    print("Couldn't generate a suitable joke after 3 attempts. Try again!")
    return "show_menu"


# --- Graph ---
def build_joke_graph() -> CompiledStateGraph:
    workflow = StateGraph(JokeState)

    workflow.add_node("show_menu", show_menu)
    workflow.add_node("update_category", update_category)
    workflow.add_node("change_language", change_language)   
    workflow.add_node("exit_bot", exit_bot)

    # if JOKE_SOURCE == "pyjokes":
    #     workflow.add_node("fetch_joke", fetch_joke)
    #     workflow.add_edge("fetch_joke", "show_menu")
    # else:
    print('Using LLM for joke generation.')
    workflow.add_node("generate_llm_joke", generate_llm_joke)
    workflow.add_node("evaluate_joke", evaluate_joke)
    workflow.add_edge("generate_llm_joke", "evaluate_joke")
    workflow.add_conditional_edges("evaluate_joke", route_after_evaluate)

    workflow.set_entry_point("show_menu")
    workflow.add_conditional_edges("show_menu", route_menu)
    workflow.add_edge("update_category", "show_menu")
    workflow.add_edge("change_language", "show_menu")
    workflow.add_edge("exit_bot", END)

    return workflow.compile()


def main():
    print(f"Joke Bot  [source: {JOKE_SOURCE}]")
    graph = build_joke_graph()
    graph.invoke(JokeState(), config={"recursion_limit": 200})


if __name__ == "__main__":
    main()
