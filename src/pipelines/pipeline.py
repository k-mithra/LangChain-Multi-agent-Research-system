"""
pipeline.py — runs the 4 workers in order and shares their work through `state`.

    Step 1: Search Agent  → state["search_results"]
    Step 2: Reader Agent  → state["scraped_content"]
    Step 3: Writer Chain  → state["report"]
    Step 4: Critic Chain  → state["feedback"]
"""

from src.agents.agent import (
    build_search_agent,
    build_reader_agent,
    writer_chain,
    critic_chain,
)


# ─────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────
def print_step(title: str) -> None:
    """Print a clear header so you can see which step is running."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def ask_agent(agent, message: str) -> str:
    """Send one message to an agent and return its final answer as text."""
    result = agent.invoke({"messages": [("user", message)]})
    return result["messages"][-1].content


# ─────────────────────────────────────────────
# The pipeline
# ─────────────────────────────────────────────
def run_research_pipeline(topic: str, max_sources: int = 2) -> dict:
    state = {"topic": topic}

    # Step 1: Search
    print_step("Step 1 - Search Agent is finding sources ...")
    state["search_results"] = ask_agent(
        build_search_agent(),
        f"Find recent, reliable and detailed information about: {topic}",
    )
    print(state["search_results"])

    # Step 2: Read
    print_step("Step 2 - Reader Agent is reading the top sources ...")
    state["scraped_content"] = ask_agent(
        build_reader_agent(),
        f"Topic: {topic}\n\n"
        f"From the search results below, pick the {max_sources} most relevant URLs "
        f"and scrape each one.\n\n"
        f"Search Results:\n{state['search_results']}",
    )
    print(state["scraped_content"])

    # Step 3: Write
    print_step("Step 3 - Writer is drafting the report ...")
    research = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"DETAILED CONTENT:\n{state['scraped_content']}"
    )
    state["report"] = writer_chain.invoke({"topic": topic, "research": research})
    print(state["report"])

    # Step 4: Review
    print_step("Step 4 - Critic is reviewing the report ...")
    state["feedback"] = critic_chain.invoke({"report": state["report"]})
    print(state["feedback"])

    return state


# ─────────────────────────────────────────────
# Run from the terminal:  python -m src.pipeline
# ─────────────────────────────────────────────
if __name__ == "__main__":
    topic = input("Enter a research topic: ").strip()
    run_research_pipeline(topic)
