import uuid
import os
from graph_init import Graph
from orchestrator import get_initial_state
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from factory import all_research_tools
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

def init_llms():
    """Initialize all language models."""
    router_llm = ChatOpenAI(model="gpt-5-nano-2025-08-07")
    
    res_llm = ChatDeepSeek(
        model="deepseek-v4-pro",
        api_key=os.getenv("DEEPSEEK_API_KEY", "")
    )
    
    # editor_llm = ChatOpenAI(
    #     model="gpt-5-nano-2025-08-07"
    # )
    editor_llm = ChatAnthropic(
        model = "claude-sonnet-4-6",
        api_key=os.getenv("ANTHROPIC_API_KEY", "")
    )
    
    writer_llm = ChatDeepSeek(
        model="deepseek-v4-flash",
        api_key=os.getenv("DEEPSEEK_API_KEY", "")
    )
    
    return router_llm, res_llm, writer_llm, editor_llm

def main():
    # 1. Initialize LLMs
    router_llm, res_llm, writer_llm, editor_llm = init_llms()

    # 2. Build the graph (fixed missing comma in args)
    app = Graph(
        router_llm=router_llm,
        res_llm=res_llm,
        writer_llm=writer_llm,
        editor_llm=editor_llm,
        tools=all_research_tools
    ).graph

    # 3. Get topic from user
    topic = input("Topic: ").strip()
    if not topic:
        print("Topic cannot be empty. Exiting.")
        return

    # 4. Start a fresh thread and get initial state
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_state = get_initial_state(topic=topic)

    print(f"\n[+] Starting graph execution for topic: '{topic}'...")

    # 5. Run the graph
    try:
        # Initial run
        app.invoke(initial_state, config=config)
        
        # Check for interrupts and handle them
        while True:
            state_snapshot = app.get_state(config)
            
            # If the graph has no next nodes, it's fully complete
            if not state_snapshot.next:
                print("\n[+] Graph execution completed.")
                break
                
            # If it's paused (waiting on interrupt), ask the user for input
            print("\n[Graph is paused waiting for human review]")
            user_response = input("Your feedback: ")
            
            # Resume the graph with the provided input
            app.invoke(Command(resume=user_response), config=config)

    except Exception as e:
        print(f"\n[-] Error running graph: {e}")

if __name__ == "__main__":
    main()