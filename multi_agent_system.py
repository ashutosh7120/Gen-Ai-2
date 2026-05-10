from __future__ import annotations

import argparse
import os
import sys
from typing import List, TypedDict, Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END


class AgentState(TypedDict, total=False):
    topic: str
    research_notes: str
    analysis: str
    draft: str
    critique: str
    approved: bool
    revision_count: int
    force_revision: bool
    history: List[str]


MAX_REVISIONS = 2

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)


def _log(state: AgentState, msg: str) -> List[str]:
    history = list(state.get("history", []))
    history.append(msg)
    print(f"  [trace] {msg}")
    return history


researcher_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a meticulous research agent. Given a topic, produce 6-10 "
     "concise bullet points covering: definition, key players, current state, "
     "open problems, and notable recent developments. Cite years when relevant."),
    ("human", "Topic: {topic}"),
])
researcher_chain = researcher_prompt | llm | StrOutputParser()


def researcher_node(state: AgentState) -> AgentState:
    notes = researcher_chain.invoke({"topic": state["topic"]})
    return {
        "research_notes": notes,
        "history": _log(state, "researcher produced notes"),
    }


analyst_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an analyst. Read the research notes and produce: "
     "(1) three key insights, (2) two tensions or trade-offs, "
     "(3) a recommended narrative angle for a short article."),
    ("human", "Topic: {topic}\n\nResearch notes:\n{research_notes}"),
])
analyst_chain = analyst_prompt | llm | StrOutputParser()


def analyst_node(state: AgentState) -> AgentState:
    analysis = analyst_chain.invoke({
        "topic": state["topic"],
        "research_notes": state["research_notes"],
    })
    return {
        "analysis": analysis,
        "history": _log(state, "analyst produced insights"),
    }


writer_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a writer. Produce a tight 250-350 word article with a clear "
     "headline, a one-line hook, and 3 short sections. If a critique is "
     "provided, address every point in it."),
    ("human",
     "Topic: {topic}\n\nResearch:\n{research_notes}\n\n"
     "Analysis:\n{analysis}\n\nPrior critique (may be empty):\n{critique}"),
])
writer_chain = writer_prompt | llm | StrOutputParser()


def writer_node(state: AgentState) -> AgentState:
    draft = writer_chain.invoke({
        "topic": state["topic"],
        "research_notes": state["research_notes"],
        "analysis": state["analysis"],
        "critique": state.get("critique", ""),
    })
    revision = state.get("revision_count", 0)
    label = "writer drafted" if revision == 0 else f"writer revised (#{revision})"
    return {
        "draft": draft,
        "history": _log(state, label),
    }


critic_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict editor. Judge the draft on accuracy vs. the research, "
     "clarity, and structure. Respond in EXACTLY this format:\n"
     "VERDICT: APPROVE or REVISE\n"
     "FEEDBACK: <one paragraph; concrete issues only, no praise>"),
    ("human",
     "Research:\n{research_notes}\n\nAnalysis:\n{analysis}\n\nDraft:\n{draft}"),
])
critic_chain = critic_prompt | llm | StrOutputParser()


def critic_node(state: AgentState) -> AgentState:
    if state.get("force_revision") and state.get("revision_count", 0) == 0:
        forced = (
            "VERDICT: REVISE\n"
            "FEEDBACK: Tighten the headline to a single concrete claim, replace "
            "any vague phrasing with numbers from the research, and ensure each "
            "section opens with a topic sentence."
        )
        return {
            "critique": forced,
            "approved": False,
            "revision_count": 1,
            "history": _log(state, "critic verdict: REVISE (forced for demo)"),
        }

    verdict_text = critic_chain.invoke({
        "research_notes": state["research_notes"],
        "analysis": state["analysis"],
        "draft": state["draft"],
    })
    approved = "APPROVE" in verdict_text.split("FEEDBACK:")[0].upper()
    revision_count = state.get("revision_count", 0) + (0 if approved else 1)
    return {
        "critique": verdict_text,
        "approved": approved,
        "revision_count": revision_count,
        "history": _log(
            state,
            f"critic verdict: {'APPROVE' if approved else 'REVISE'}",
        ),
    }


def route_after_critic(state: AgentState) -> Literal["writer", "__end__"]:
    if state.get("approved"):
        return END
    if state.get("revision_count", 0) >= MAX_REVISIONS:
        return END
    return "writer"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges("critic", route_after_critic, {
        "writer": "writer",
        END: END,
    })
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent LangGraph demo")
    parser.add_argument("topic", nargs="*")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--force-revision", action="store_true")
    args = parser.parse_args()

    app = build_graph()

    if args.graph:
        print(app.get_graph().draw_mermaid())
        return

    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set.")

    topic = " ".join(args.topic) or "impact of small language models on edge devices"
    print(f"\n=== Multi-agent run ===\nTopic: {topic}\n")

    final_state: AgentState = app.invoke({
        "topic": topic,
        "revision_count": 0,
        "force_revision": args.force_revision,
        "history": [],
    })

    print("\n--- Trace ---")
    for step in final_state.get("history", []):
        print(f"- {step}")

    print("\n--- Final critique ---")
    print(final_state.get("critique", ""))

    print("\n--- Final draft ---")
    print(final_state.get("draft", ""))


if __name__ == "__main__":
    main()
