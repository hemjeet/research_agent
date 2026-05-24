# import libraries
from langchain_core.messages import HumanMessage, AIMessageChunk, ToolMessage, AIMessage, SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from agents import RouterAgent, ResearchAgent, WriterAgent, EditorAgent
from orchestrator import PipelineState, get_initial_state
from factory import all_research_tools
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver


class Graph:
    def __init__(self, router_llm, res_llm, writer_llm, editor_llm, tools):
        self.router_llm = router_llm
        self.res_llm = res_llm
        self.writer_llm = writer_llm
        self.editor_llm = editor_llm
        self.tools = tools
        self.graph = self._build_graph()
    
    def _router_node(self, state: PipelineState):
        return RouterAgent(llm=self.router_llm).run(state)
    def _research_node(self, state: PipelineState):
        return ResearchAgent(llm=self.res_llm, tools=self.tools).run(state)
    def _writer_node(self, state: PipelineState):
        return WriterAgent(llm=self.writer_llm).run(state)
    def _editor_node(self, state: PipelineState):
        return EditorAgent(llm=self.editor_llm).run(state)
    
    def _human_review_node(self, state: PipelineState):
        print("\n" + "="*55)
        print("👤 HUMAN REVIEW REQUIRED")
        print("="*55)
        print(f"\nTopic: {state['topic']}")
        print(f"Quality Score: {state.get('quality_score')}/10")
        print(f"Content Type: {state.get('content_type')}")
        print("\n--- DRAFT ARTICLE ---")
        print(state.get("draft", "No draft available"))
        print("--- END OF DRAFT ---\n")

        human_feedback = interrupt({
        "question": (
            "Review the article above.\n"
            "Type 'approve' to publish.\n"
            "Or describe what changes you want:"
        ),
        "draft": state.get("draft")
    })
        
        if human_feedback.strip().lower() == 'approve':
            print("\n✅ Human approved the article!")
            return {
                "human_decision": "approved",
                "human_feedback": None,
                "messages": [HumanMessage(content="Approved")]
            }
        else:
            print(f"\n📝 Human requested changes: {human_feedback}")
            return {
                "human_decision": "change_requested",
                "human_feedback": human_feedback,
                "messages": [HumanMessage(content=f"Changes requested: {human_feedback}")]
            }
    
    def _fail_node(self, state: PipelineState) -> dict:
        """Terminal failure node — pipeline gave up."""
        reason = state.get("error", "Maximum retries exceeded")
        print(f"\n❌ Pipeline failed: {reason}")
        return {
            "failed":   True,
            "error":    reason,
            "messages": [AIMessage(content=f"Pipeline failed: {reason}")]
        }
    
    def _route_after_router(self, state: PipelineState) -> str:
        content_type = state.get("content_type", 'technical')
        if content_type == 'simple':
            print("   [Router] Simple content → skipping research")
            return "writer"
        else:
            print("   [Router] Complex content → research needed")
            return "research"
    
    def _route_after_research(self, state: PipelineState) -> str:
        quality = state.get("research_quality") or 0
        attempts = state.get("research_attempts", 0)

        if quality > 6:
            print("   [Research Router] Quality good → routing to writer")
            return "writer"
        if attempts >= 6: 
            print("   [Research Router] Max iterations reached → forcing failure")
            return "fails"
        last_message = state['messages'][-1]
        if hasattr(last_message, 'tool_calls') or last_message.tool_calls:
            print("   [Research Router] Tool call detected → routing to tools")
            return "tools"
        return "research"
    
    def _route_after_writer(self, state: PipelineState) -> str:
        quality = state.get("quality_score") or 0
        attempts = state.get("write_attempts", 0)

        if quality >= 7:
            print("   [Writer Router] Quality good → routing to human review")
            return "human_review"
        if attempts >= 3:
            print("   [Writer Router] Max write attempts reached → forcing failure")
            return "fails"
        print("   [Writer Router] Quality low → retrying draft")
        return "writer"
    
    def _route_after_human(self, state: PipelineState) -> str:
        decision = state.get('human_decision')
        if decision == 'approved':
            print("   [Human Router] Approved → editor")
            return "editor"
        print("   [Human Router] Changes requested → writer")
        return "writer"
    
    def _build_graph(self):
        graph = StateGraph(PipelineState)

        # ── Add nodes ──────────────────────────────────────────
        graph.add_node("router",       self._router_node)
        graph.add_node("research",     self._research_node)
        graph.add_node("writer",       self._writer_node)
        graph.add_node("human_review", self._human_review_node)
        graph.add_node("editor",       self._editor_node)
        graph.add_node("fails",         self._fail_node)
        graph.add_node("tools", ToolNode(all_research_tools))

        graph.add_edge(START, 'router')

        # ── Conditional edge 1: after router ──────────────────
        graph.add_conditional_edges(
            "router", self._route_after_router, {
                "writer": "writer",
                "research":  "research"
            }
        )
        

        # ── Conditional edge 2: after research ────────────────
        graph.add_conditional_edges(
            "research", self._route_after_research, {
                "tools": "tools",
                "writer": "writer",
                "research": "research",
                "fails": "fails"

            }
        )
        graph.add_edge("tools", "research")

        # ── Conditional edge 3: after writer ──────────────────
        graph.add_conditional_edges(
            "writer", self._route_after_writer, {
                "human_review": "human_review",
                "writer": "writer",
                "fails": "fails"
            }
        )

        # ── Conditional edge 4: after human review ────────────
        graph.add_conditional_edges(
            "human_review", self._route_after_human, {
                "editor": "editor",
                "writer": "writer"
            }
        )
        
        graph.add_edge("editor", END)
        graph.add_edge("fails", END)

        memory = MemorySaver()

        return graph.compile(checkpointer=memory)


