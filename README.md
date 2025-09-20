# LangGraph ReAct Agent with Function Calling

A ReAct (Reasoning and Acting) agent implementation using LangGraph with function calling capabilities.

## Features

- **ReAct Pattern**: Combines reasoning and acting in an iterative loop
- **Function Calling**: Uses tools like Tavily search and custom functions
- **LangGraph Integration**: State graph-based workflow management
- **OpenAI Integration**: Uses GPT-4o-mini for reasoning

## Setup

1. Install dependencies:
   ```bash
   poetry install
   ```

2. Set up environment variables:
   ```bash
   # Create .env file with your API keys
   OPENAI_API_KEY=your_openai_api_key_here
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

3. Run the application:
   ```bash
   poetry run python main.py
   ```

## Project Structure

- `main.py`: Main application with StateGraph workflow
- `react.py`: Tool definitions and LLM setup
- `nodes.py`: Agent reasoning and tool execution nodes
- `flow.png`: Generated workflow diagram

## Tools Available

- **TavilySearch**: Web search functionality
- **triple**: Custom function to triple numbers
