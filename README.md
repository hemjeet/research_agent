# Agentic AI Research & Writing Pipeline

This project is a LangGraph-based multi-agent workflow designed to autonomously research a given topic, draft an article, request human feedback, and polish the final output. It leverages various language models (OpenAI, DeepSeek, Anthropic) to handle different stages of the content creation process.

## Architecture

The workflow consists of several specialized agents orchestrated via LangGraph:
1. **Router Agent**: Classifies the user's topic into a content type (`technical`, `marketing`, `simple`) to determine the research and writing strategy.
2. **Research Agent**: Uses tools (DuckDuckGo, Wikipedia, Calculator, local FAISS Knowledge Base) to gather comprehensive information. It intelligently loops to fetch more data until it has enough context.
3. **Writer Agent**: Drafts an article based on the gathered research and evaluates its own quality.
4. **Human Review (Interrupt)**: Pauses the graph and presents the draft to a human user in the terminal for approval or change requests.
5. **Editor Agent**: Polishes the final approved draft for grammar, flow, and readability.

## Setup

1. **Clone the repository** and navigate to the project directory.
2. **Install dependencies**:
   ```bash
   pip install langchain-core langchain-openai langchain-deepseek langchain-anthropic langchain-community langgraph python-dotenv beautifulsoup4 requests faiss-cpu duckduckgo-search
   ```
3. **Set up Environment Variables**:
   Create a `.env` file in the root directory and add your API keys:
   ```env
   OPENAI_API_KEY=your_openai_api_key
   DEEPSEEK_API_KEY=your_deepseek_api_key
   ANTHROPIC_API_KEY=your_anthropic_api_key
   ```

## Usage

Run the main script to start the multi-agent pipeline:

```bash
python main.py
```

1. You will be prompted to enter a **Topic**.
2. The Research Agent will begin calling web search tools and outputting its progress.
3. Once a draft is generated, execution will pause for **Human Review**. You can type `approve` to finalize it or request specific changes.
4. The Editor Agent will polish the final article and complete the run.
