import logging
from dotenv import load_dotenv
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from react import llm, tools

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

SYSYEM_MESSAGE = """
You are a helpful assistant that can use tools to answer questions.
"""


def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    Run the agent reasoning node.
    """
    logger.info("🧠 AGENT_REASON Node - Starting reasoning...")
    logger.info(f"📥 Input messages count: {len(state['messages'])}")

    # Log the last few messages for context
    for i, msg in enumerate(
        state["messages"][-3:], start=max(0, len(state["messages"]) - 3)
    ):
        msg_type = type(msg).__name__
        content_preview = (
            str(msg.content)[:100] + "..."
            if len(str(msg.content)) > 100
            else str(msg.content)
        )
        logger.info(f"  Message [{i}] ({msg_type}): {content_preview}")

    # Invoke LLM
    logger.info("🤖 Invoking LLM with system message and conversation history...")
    response = llm.invoke(
        [{"role": "system", "content": SYSYEM_MESSAGE}, *state["messages"]]
    )

    # Log LLM response details
    logger.info("📤 LLM Response received:")
    logger.info(f"  Content: {response.content}")
    logger.info(f"  Has tool calls: {bool(response.tool_calls)}")

    if response.tool_calls:
        logger.info(f"  🔧 Tool calls ({len(response.tool_calls)}):")
        for i, tool_call in enumerate(response.tool_calls):
            logger.info(f"    [{i}] {tool_call['name']} with args: {tool_call['args']}")
    else:
        logger.info("  ✅ No tool calls - ready to end")

    logger.info("🧠 AGENT_REASON Node - Completed\n")
    return {"messages": [response]}


def logged_tool_node(state: MessagesState) -> MessagesState:
    """
    Wrapper around ToolNode to add logging
    """
    logger.info("🔧 ACT Node - Starting tool execution...")

    last_message = state["messages"][-1]
    if last_message.tool_calls:
        logger.info(f"📋 Executing {len(last_message.tool_calls)} tool(s):")
        for i, tool_call in enumerate(last_message.tool_calls):
            logger.info(f"  [{i}] Running {tool_call['name']}({tool_call['args']})")

    # Execute tools using the original ToolNode
    result = tool_node.invoke(state)

    # Log tool execution results
    logger.info("📤 Tool execution results:")
    new_messages = result["messages"]
    for i, msg in enumerate(new_messages):
        if hasattr(msg, "content"):
            content_preview = (
                str(msg.content)[:150] + "..."
                if len(str(msg.content)) > 150
                else str(msg.content)
            )
            logger.info(f"  Tool result [{i}]: {content_preview}")

    logger.info("🔧 ACT Node - Completed\n")
    return result


# Create the original tool node but wrap it with logging
tool_node = ToolNode(tools)
