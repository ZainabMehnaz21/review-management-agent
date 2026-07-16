from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from nodes import classify_review, draft_reply, crisis_alert

# Define State Schema
class ReviewState(TypedDict):
    review_text: str
    reviewer_name: str
    rating: int
    sentiment: Optional[str]
    draft_reply: Optional[str]
    status: Optional[str]

# Define Router
def route_sentiment(state: ReviewState) -> str:
    sentiment = state.get("sentiment", "unknown")
    if sentiment in ["positive", "negative"]:
        return "draft_reply"
    elif sentiment == "crisis":
        return "crisis_alert"
    else:
        # Unknown/error sentiment goes directly to END; status is already updated in classify_review
        return "END"

# Build Graph
workflow = StateGraph(ReviewState)

# Add nodes
workflow.add_node("classify_review", classify_review)
workflow.add_node("draft_reply", draft_reply)
workflow.add_node("crisis_alert", crisis_alert)

# Set entry point
workflow.set_entry_point("classify_review")

# Add conditional edges from classification
workflow.add_conditional_edges(
    "classify_review",
    route_sentiment,
    {
        "draft_reply": "draft_reply",
        "crisis_alert": "crisis_alert",
        "END": END
    }
)

# Connect final nodes to END
workflow.add_edge("draft_reply", END)
workflow.add_edge("crisis_alert", END)

# Compile graph with Memory Saver checkpointing
memory = InMemorySaver()
app_graph = workflow.compile(checkpointer=memory)

# CLI Test runner
if __name__ == "__main__":
    import os
    from sample_reviews import SAMPLE_REVIEWS
    from dotenv import load_dotenv
    
    load_dotenv()
    
    import sys
    # Reconfigure stdout to use UTF-8 to prevent encoding errors on Windows
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
            
    if not os.getenv("GROQ_API_KEY"):
        print("Warning: GROQ_API_KEY is not set. Please set it in your environment or a .env file to run LLM operations.")
        print("Using dummy key for schema/graph compiling check...")
        os.environ["GROQ_API_KEY"] = "mock_key"

    print("--- LangGraph Review Agent Test Suite ---")
    print(f"Loaded {len(SAMPLE_REVIEWS)} sample reviews. Starting graph processing...\n")
    
    for i, review in enumerate(SAMPLE_REVIEWS, start=1):
        print(f"\nProcessing Review #{i} by {review['reviewer_name']} ({review['rating']}/5 Stars)")
        print(f"Text: \"{review['review_text']}\"")
        
        # Thread config for InMemorySaver checkpointing
        config = {"configurable": {"thread_id": review["id"]}}
        
        # Run state through the graph
        initial_state = {
            "review_text": review["review_text"],
            "reviewer_name": review["reviewer_name"],
            "rating": review["rating"],
            "sentiment": None,
            "draft_reply": None,
            "status": "new"
        }
        
        try:
            # We will run this synchronously for the test
            final_state = app_graph.invoke(initial_state, config=config)
            print(f"Result Sentiment: {final_state.get('sentiment')}")
            print(f"Result Status: {final_state.get('status')}")
            print(f"Draft/Alert Output:\n{final_state.get('draft_reply')}")
            print("-" * 50)
        except Exception as e:
            print(f"❌ Failed running review through graph: {e}")
            print("-" * 50)
