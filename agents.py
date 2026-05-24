# import libraries
import json
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from config import ROUTER_PROMPT, RESEARCHER_PROMPT, QUALITY_CHECK_PROMPT, WRITER_PROMPTS, QUALITY_PROMPT, EDITOR_PROMPT
from orchestrator import PipelineState


# Router Agent that classifies the content type of the article to be written
class RouterAgent:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state: PipelineState) -> PipelineState:
        # Create the prompt for the router
        prompt = ROUTER_PROMPT.replace("X", state['topic'])
        
        # Get the content type from the LLM
        response = self.llm.invoke([
            SystemMessage(content=ROUTER_PROMPT),
            HumanMessage(content=f"Classify this request: {state['topic']}")
        ])
        content_type = response.content.strip().lower()
        
        # Validate the content type
        if content_type not in ["technical", "marketing", "simple"]:
            raise ValueError(f"Invalid content type: {content_type}")
        
        return {
            'content_type': content_type,
            "messages": [AIMessage(content=f"Classified as: {content_type} content.")]        
            }
    
#-------------research agent-----------------------#
class ResearchAgent:
    def __init__(self, llm, tools):
        self.llm = llm
        self.tools = tools

    def run(self, state: PipelineState) -> PipelineState:
        attempts = state.get('research_attempts', 0) + 1
        print(f"\n🔍 Research Agent working... (attempt {attempts})")

        content_type = state.get("content_type", "technical")

        query = f"""
    Research this topic thoroughly: {state['topic']}
    Content type needed: {content_type}

    Gather core concepts, recent developments, and practical applications.

    CRITICAL INSTRUCTIONS:
    1. Review your message history. If you have already tried searching and the tools returned errors or empty results, DO NOT search again.
    2. If you have enough information to write a basic summary, DO NOT call any more tools.
    3. If the tools are failing, simply output a final summary stating what you know and that further research was blocked."""
        
        try:
            safe_messages = state.get('messages', [])
            if safe_messages and getattr(safe_messages[-1], 'tool_calls', None):
                print("   [Warning] Orphaned tool call detected. Removing to prevent 400 error.")
                safe_messages = safe_messages[:-1]
            messages_to_send = [
                SystemMessage(content=RESEARCHER_PROMPT),
                HumanMessage(content=query)
            ] + safe_messages

            if safe_messages:
                last_message = safe_messages[-1]
                if last_message.type == "tool":
                    print(f"   [Tool Output] {last_message.content[:150]}...")
            
            # Force summary on 5th attempt to prevent infinite loops
            if attempts >= 5:
                print("   [Research] Max tool calls reached. Forcing summary.")
                llm_to_use = self.llm
            else:
                llm_to_use = self.llm.bind_tools(self.tools)
                
            result = llm_to_use.invoke(messages_to_send)
            
            if getattr(result, "tool_calls", None):
                print(f"   Calling tools: {[t['name'] for t in result.tool_calls]}")
                return {'messages':[result], 'research_attempts': attempts}
            # if no tool call, extract content and finalize research
            research_content = result.content.strip()
        except Exception as e:
            print(f"   [Error] Research agent failed: {e}")
            research_content = f"Research failed after {attempts} attempts. Last error: {str(e)}"
        
        # Score the research quality
        try:
            quality_response = self.llm.invoke([
                SystemMessage(content=QUALITY_CHECK_PROMPT),
                HumanMessage(content=research_content)
            ])
            clean_json = quality_response.content.replace("```json", "").replace("```", "").strip()
            quality_data = json.loads(clean_json)
            quality_score = quality_data.get("score", 0)
            print(f"   Research quality score: {quality_score}/10")
        except Exception as e:
            print(f"   Failed to parse quality JSON: {e}")
            quality_score = 5
            quality_reason = "Could not evaluate due to formatting error."
        return {
            'research': research_content,
            'research_quality': quality_score,
            'research_attempts': attempts,
            "messages": [AIMessage(content=f"Research completed with quality score: {quality_score}/10")]
        }

#-------------writer agent-----------------------#
class WriterAgent:
    def __init__(self, llm):
        self.llm = llm
    
    def run(self, state: PipelineState) -> dict:
        attempts       = state.get("write_attempts", 0) + 1
        content_type   = state.get("content_type", "technical")
        human_feedback = state.get("human_feedback")

        print(f"\n✍️  Writer Agent working... (attempt {attempts})")

        system_prompt = WRITER_PROMPTS.get(content_type, WRITER_PROMPTS["technical"])
        # Include human feedback if revising
        feedback_section = ""
        if human_feedback:
            feedback_section = f"""
IMPORTANT — Human reviewer requested these changes:
{human_feedback}

Make sure to address ALL of these points in your revision."""

        user_prompt = f"""
Topic: {state['topic']}
Content type: {content_type}

Research notes to base article on:
{state.get('research', 'No research available — use general knowledge.')}
{feedback_section}
"""
        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        draft = response.content.strip()

        # Score the draft
        quality_response = self.llm.invoke([
            SystemMessage(content=QUALITY_PROMPT),
            HumanMessage(content=f"Topic: {state['topic']}\n\nArticle:\n{draft}")
        ])

        try:
            clean_json      = quality_response.content.replace("```json", "").replace("```", "").strip()
            quality_data    = json.loads(clean_json)
            quality_score   = quality_data.get("score", 5)
            quality_issues  = quality_data.get("issues", [])
            quality_reason  = quality_data.get("reason", "")
            print(f"   Draft quality score: {quality_score}/10")
        except Exception as e:
            print(f"   Failed to parse quality JSON: {e}")
            quality_score = 5
            quality_reason = "Could not evaluate due to formatting error."
        return {
            'draft': draft,
            'quality_score': quality_score,
            'write_attempts': attempts,
            "messages": [AIMessage(content=f"Draft completed with quality score: {quality_score}/10")]
        }
    

class EditorAgent:
    def __init__(self, llm):
        self.llm = llm
    
    def run(self, state: PipelineState) -> dict:
        # For simplicity, editor just approves the draft without changes
        print("\n📝 Editor Agent polishing article...")

        response = self.llm.invoke([
            SystemMessage(content = EDITOR_PROMPT),
            HumanMessage(content=f"""
Topic: {state['topic']}
Content type: {state.get('content_type', 'technical')}

Article to polish:
{state.get('draft', '')}

Return the complete polished version:""")
        ])

        final_post = response.content.strip()
        word_count = len(final_post.split())
        print(f"   Final article: {word_count} words")
        print(f"   Polishing complete ✅")

        return {
            'final_post': final_post,
            "messages": [AIMessage(content=f"Article polished and finalized. Word count: {word_count}")]
        }