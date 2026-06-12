# =============================================================================
# Meeting Notes Organizer -- A LangGraph Parallel Workflow Project
# =============================================================================
#
# This project takes raw, messy meeting notes (bullet points, half-sentences,
# typos) and turns them into a clean, structured summary using LangGraph.
#
# WHAT THIS DOES:
# A user pastes messy meeting notes. The system runs 3 extraction engines in
# PARALLEL (discussion points, decisions, action items), then a decision node
# inspects all three outputs and decides whether the notes are COMPLETE (a
# polished summary is produced) or HAVE GAPS (a summary plus a "missing info"
# section is produced).
#
# LANGGRAPH CONCEPTS COVERED:
# 1. State Management (Pydantic) -- raw notes + extracted parts flow through
# 2. Nodes -- each function does one job (extract discussions, decisions, etc.)
# 3. Parallel Execution -- 3 extraction nodes run at the same time
# 4. Fan-in -- waiting for all 3 outputs before evaluating completeness
# 5. Conditional Edges -- routing to complete vs gapped summary
# 6. Graph Compilation -- turning the graph definition into a runnable app
#
# GRAPH STRUCTURE:
#
#   START
#     |
#   understand_notes
#     |
#     +---> extract_discussion_points -+
#     |                                |
#     +---> extract_decisions ---------+---> evaluate_completeness
#     |                                |         |
#     +---> extract_action_items ------+    (conditional)
#                                         /          \
#                                   complete?      has_gaps?
#                                       |               |
#                          complete_meeting_summary   meeting_summary_with_gaps
#                                       |               |
#                                       END             END
#
# HOW TO RUN:
#   python meeting_notes_graph.py
#
# DEPENDENCIES (same as requirements.txt):
#   langgraph, langchain-openai, python-dotenv, pydantic
#
# =============================================================================

import sys
import operator
import json
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


class MeetingNotesState(BaseModel):
    raw_notes: str = ""
    notes_overview: str = ""
    discussion_points: str = ""
    decisions: str = ""
    action_items: str = ""
    has_gaps: bool = False
    gap_reason: str = ""
    missing_details: str = ""
    final_summary: str = ""
    messages: Annotated[list, operator.add] = []


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)


def understand_notes(state: MeetingNotesState) -> dict:
    response = llm.invoke(
        f"You are a meeting-notes assistant. "
        f"A user pasted these raw notes:\n\n'''{state.raw_notes}'''\n\n"
        f"In 1-2 sentences, give a brief acknowledgement of what the meeting "
        f"appears to be about. Then classify the note quality on a new line as: "
        f"Quality: TIDY, MESSY, or FRAGMENTED"
    )
    return {
        "notes_overview": response.content,
        "messages": [f"[understand_notes] {response.content}"]
    }


def extract_discussion_points(state: MeetingNotesState) -> dict:
    response = llm.invoke(
        f"You are a discussion-topic extractor. "
        f"From the meeting notes below, list the main DISCUSSION TOPICS that "
        f"were talked about (NOT decisions, NOT action items -- just topics "
        f"raised).\n\n"
        f"Meeting notes:\n'''{state.raw_notes}'''\n\n"
        f"Rules:\n"
        f"- Output a short bulleted list (one line per topic).\n"
        f"- Use clean, professional phrasing.\n"
        f"- Do not invent topics not in the notes.\n"
        f"- If no discussion topics exist, output exactly: 'No discussion topics identified.'"
    )
    return {
        "discussion_points": response.content,
        "messages": [f"[extract_discussion_points] Done"]
    }


def extract_decisions(state: MeetingNotesState) -> dict:
    response = llm.invoke(
        f"You are a decision extractor. "
        f"From the meeting notes below, list every explicit DECISION that was "
        f"made (a chosen direction, an approval, a rejection, or an agreed "
        f"outcome).\n\n"
        f"Meeting notes:\n'''{state.raw_notes}'''\n\n"
        f"Rules:\n"
        f"- Output a short bulleted list (one decision per line).\n"
        f"- Only include statements that clearly indicate a decision.\n"
        f"- Do not invent decisions not in the notes.\n"
        f"- If no decisions exist, output exactly: 'No explicit decisions recorded.'"
    )
    return {
        "decisions": response.content,
        "messages": [f"[extract_decisions] Done"]
    }


def extract_action_items(state: MeetingNotesState) -> dict:
    response = llm.invoke(
        f"You are an action-item extractor. "
        f"From the meeting notes below, list every action item -- every task "
        f"someone agreed to do or was assigned.\n\n"
        f"Meeting notes:\n'''{state.raw_notes}'''\n\n"
        f"Rules:\n"
        f"- Output ONE line per item in this exact format: [Owner] - [Task] - [Deadline]\n"
        f"- If the owner is missing, write 'Unassigned'.\n"
        f"- If the deadline is missing, write 'TBD'.\n"
        f"- Do not invent action items not in the notes.\n"
        f"- If no action items exist, output exactly: 'No action items identified.'"
    )
    return {
        "action_items": response.content,
        "messages": [f"[extract_action_items] Done"]
    }


def evaluate_completeness(state: MeetingNotesState) -> dict:
    response = llm.invoke(
        f"You are a meeting-notes completeness checker.\n\n"
        f"Here is what was extracted from the raw notes:\n\n"
        f"DISCUSSION POINTS:\n{state.discussion_points}\n\n"
        f"DECISIONS:\n{state.decisions}\n\n"
        f"ACTION ITEMS:\n{state.action_items}\n\n"
        f"Decide: are these meeting notes COMPLETE (the three sections together "
        f"give a coherent record of the meeting) or do they HAVE GAPS (one or "
        f"more sections is empty, vague, or clearly missing key details such as "
        f"owners, deadlines, or follow-ups)?\n\n"
        f"Reply STRICTLY in this JSON format (no other text):\n"
        f'{{"has_gaps": true/false, "reason": "one sentence explanation", '
        f'"missing_details": "comma-separated list of what is missing, or '
        f'empty string if complete"}}'
    )
    try:
        result = json.loads(response.content)
        has_gaps = result["has_gaps"]
        reason = result["reason"]
        missing = result.get("missing_details", "")
    except (json.JSONDecodeError, KeyError):
        has_gaps = False
        reason = "Could not parse decision, defaulting to complete summary."
        missing = ""

    return {
        "has_gaps": has_gaps,
        "gap_reason": reason,
        "missing_details": missing,
        "messages": [f"[evaluate_completeness] has_gaps={has_gaps}"]
    }


def complete_meeting_summary(state: MeetingNotesState) -> dict:
    response = llm.invoke(
        f"You are an executive assistant. The meeting notes below are complete "
        f"enough to produce a polished summary.\n\n"
        f"DISCUSSION POINTS:\n{state.discussion_points}\n\n"
        f"DECISIONS:\n{state.decisions}\n\n"
        f"ACTION ITEMS:\n{state.action_items}\n\n"
        f"Produce a clean meeting summary with these headings, in this order:\n"
        f"  ## Discussion Points\n"
        f"  ## Decisions Made\n"
        f"  ## Action Items\n"
        f"Use bullet points under each heading. Keep it concise and professional. "
        f"End with a one-line closing note that the record looks complete."
    )
    return {
        "final_summary": (
            f"COMPLETE MEETING SUMMARY\n"
            f"{'=' * 45}\n"
            f"{response.content}"
        ),
        "messages": [f"[complete_meeting_summary] Generated polished summary"]
    }


def meeting_summary_with_gaps(state: MeetingNotesState) -> dict:
    response = llm.invoke(
        f"You are an executive assistant. The meeting notes below are usable "
        f"but have GAPS that need follow-up.\n\n"
        f"DISCUSSION POINTS:\n{state.discussion_points}\n\n"
        f"DECISIONS:\n{state.decisions}\n\n"
        f"ACTION ITEMS:\n{state.action_items}\n\n"
        f"REASON THE NOTES ARE INCOMPLETE: {state.gap_reason}\n"
        f"WHAT APPEARS MISSING: {state.missing_details}\n\n"
        f"Produce a summary with these headings, in this order:\n"
        f"  ## Discussion Points\n"
        f"  ## Decisions Made\n"
        f"  ## Action Items\n"
        f"  ## Missing Details / Follow-up Needed\n"
        f"Under 'Missing Details', list the specific items the meeting organiser "
        f"should clarify (missing owners, missing deadlines, vague decisions, "
        f"etc.). Keep it concise and professional."
    )
    return {
        "final_summary": (
            f"MEETING SUMMARY WITH GAPS\n"
            f"{'=' * 45}\n"
            f"{response.content}"
        ),
        "messages": [f"[meeting_summary_with_gaps] Generated summary with gap warnings"]
    }


def route_after_decision(state: MeetingNotesState) -> str:
    if state.has_gaps:
        return "with_gaps"
    else:
        return "complete"


graph = StateGraph(MeetingNotesState)

graph.add_node("understand_notes", understand_notes)
graph.add_node("extract_discussion_points", extract_discussion_points)
graph.add_node("extract_decisions", extract_decisions)
graph.add_node("extract_action_items", extract_action_items)
graph.add_node("evaluate_completeness", evaluate_completeness)
graph.add_node("complete_meeting_summary", complete_meeting_summary)
graph.add_node("meeting_summary_with_gaps", meeting_summary_with_gaps)

graph.add_edge(START, "understand_notes")

graph.add_edge("understand_notes", "extract_discussion_points")
graph.add_edge("understand_notes", "extract_decisions")
graph.add_edge("understand_notes", "extract_action_items")

graph.add_edge("extract_discussion_points", "evaluate_completeness")
graph.add_edge("extract_decisions", "evaluate_completeness")
graph.add_edge("extract_action_items", "evaluate_completeness")

graph.add_conditional_edges(
    "evaluate_completeness",
    route_after_decision,
    {
        "complete": "complete_meeting_summary",
        "with_gaps": "meeting_summary_with_gaps",
    }
)

graph.add_edge("complete_meeting_summary", END)
graph.add_edge("meeting_summary_with_gaps", END)

app = graph.compile()


def run_meeting_notes_organizer(notes: str):
    print("=" * 55)
    print("  MEETING NOTES ORGANIZER")
    print(f"  Notes received: {len(notes)} chars")
    print("=" * 55)

    result = app.invoke({
        "raw_notes": notes,
        "messages": [],
    })

    print("\n" + "=" * 55)
    print("  YOUR ORGANIZED MEETING SUMMARY")
    print("=" * 55)
    print(f"\n{result['final_summary']}")

    print("\n" + "-" * 55)
    print("  MESSAGE LOG")
    print("-" * 55)
    for msg in result["messages"]:
        print(f"  {msg}")

    return result


def _read_multiline_notes() -> str:
    print("  Paste your meeting notes below.")
    print("  When done, type END on its own line (or 'quit' to exit).\n")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().lower() in ("quit", "exit", "q"):
            return "__QUIT__"
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  MEETING NOTES ORGANIZER")
    print("=" * 55)
    print("\n  Paste your messy meeting notes and I'll organize them")
    print("  into a clean summary with discussion points, decisions,")
    print("  and action items.\n")

    while True:
        notes = _read_multiline_notes()

        if notes == "__QUIT__":
            print("\n  Goodbye!\n")
            break

        if not notes:
            print("\n  No notes received. Please paste something.\n")
            continue

        run_meeting_notes_organizer(notes)
        print("\n")
