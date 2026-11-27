"""
agents.py — the 4 workers of the research system.

    Search Agent  → finds sources       (uses web_search tool)
    Reader Agent  → reads the sources   (uses scrape_url tool)
    Writer Chain  → writes the report   (no tools)
    Critic Chain  → reviews the report  (no tools)
"""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.tools.tools import web_search, scrape_url

load_dotenv()


# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
# temperature=0 → same input gives the same output (more reliable tool calls)
# Other good choice: "llama-3.3-70b-versatile"
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


# ─────────────────────────────────────────────
# Agent 1: Search Agent
# ─────────────────────────────────────────────
SEARCH_PROMPT = """You are a research search agent.
Use the web_search tool to find recent and reliable sources on the user's topic.
Return the best 3-5 sources as a list, each with its title, URL and a one-line summary."""


def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt=SEARCH_PROMPT,
    )


# ─────────────────────────────────────────────
# Agent 2: Reader Agent
# ─────────────────────────────────────────────
READER_PROMPT = """You are a research reader agent.
You will receive a list of URLs. Use the scrape_url tool to read each one.
If a URL fails, skip it and continue with the next.
Return the key facts from each page as bullet points, with the URL under each group."""


def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt=READER_PROMPT,
    )


# ─────────────────────────────────────────────
# Chain 3: Writer
# ─────────────────────────────────────────────
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Use only facts from the research above. Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()


# ─────────────────────────────────────────────
# Chain 4: Critic
# ─────────────────────────────────────────────
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()
