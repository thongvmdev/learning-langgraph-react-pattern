import logging
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, END

from nodes import run_agent_reasoning, logged_tool_node

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1


def should_continue(state: MessagesState) -> str:
    """
    Decision function with logging
    """
    logger.info("🤔 DECISION Point - should_continue()")

    last_message = state["messages"][LAST]
    has_tool_calls = bool(last_message.tool_calls)

    logger.info(f"📊 Decision analysis:")
    logger.info(f"  Last message type: {type(last_message).__name__}")
    logger.info(f"  Has tool calls: {has_tool_calls}")

    if has_tool_calls:
        logger.info(
            f"  🔄 Decision: Continue to ACT (execute {len(last_message.tool_calls)} tools)"
        )
        return ACT
    else:
        logger.info(f"  🏁 Decision: END (no more tools needed)")
        return END


def log_flow_start(initial_input):
    """Log the flow initialization"""
    logger.info("=" * 80)
    logger.info("🚀 LANGGRAPH FLOW STARTED")
    logger.info("=" * 80)
    logger.info(f"Initial user input: {initial_input}")
    logger.info("Flow: AGENT_REASON → should_continue → [ACT → AGENT_REASON] → END")
    logger.info("=" * 80)


def log_flow_end(final_result):
    """Log the flow completion"""
    logger.info("=" * 80)
    logger.info("🎯 LANGGRAPH FLOW COMPLETED")
    logger.info("=" * 80)
    logger.info(f"Total messages in final state: {len(final_result['messages'])}")
    logger.info(f"Final response: {final_result['messages'][LAST].content}")
    logger.info("=" * 80)


# Build the flow
flow = StateGraph(MessagesState)

flow.add_node(AGENT_REASON, run_agent_reasoning)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, logged_tool_node)  # Use the logged version

flow.add_conditional_edges(AGENT_REASON, should_continue, {END: END, ACT: ACT})
flow.add_edge(ACT, AGENT_REASON)

app = flow.compile()
# app.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")

    user_input = "What is the temperature in Tokyo? List it and then triple it"

    # Log flow start
    log_flow_start(user_input)

    # Execute the flow
    res = app.invoke({"messages": [HumanMessage(content=user_input)]})

    # Log flow end
    log_flow_end(res)

    print(f"\nFinal Answer: {res['messages'][LAST].content}")
