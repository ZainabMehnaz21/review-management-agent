import streamlit as st
import os
from dotenv import load_dotenv

# Set page configuration with a premium look
st.set_page_config(
    page_title="Review AI Agent Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()

# App styling using custom CSS
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Card style for reviews */
    .review-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        transition: all 0.3s ease;
    }
    .review-card:hover {
        border-color: rgba(255, 255, 255, 0.2);
        background: rgba(255, 255, 255, 0.05);
        transform: translateY(-2px);
    }
    
    /* Sentiment badges */
    .badge {
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-positive {
        background-color: rgba(46, 204, 113, 0.15);
        color: #2ecc71;
        border: 1px solid rgba(46, 204, 113, 0.3);
    }
    .badge-negative {
        background-color: rgba(241, 196, 15, 0.15);
        color: #f1c40f;
        border: 1px solid rgba(241, 196, 15, 0.3);
    }
    .badge-crisis {
        background-color: rgba(231, 76, 60, 0.15);
        color: #e74c3c;
        border: 1px solid rgba(231, 76, 60, 0.3);
    }
    .badge-unknown {
        background-color: rgba(149, 165, 166, 0.15);
        color: #95a5a6;
        border: 1px solid rgba(149, 165, 166, 0.3);
    }
    
    /* Status badges */
    .status-badge {
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: bold;
        text-transform: uppercase;
        display: inline-block;
        margin-left: 6px;
    }
    .status-new { background-color: #3498db; color: white; }
    .status-pending { background-color: #f39c12; color: white; }
    .status-approved { background-color: #27ae60; color: white; }
    .status-rejected { background-color: #7f8c8d; color: white; }
    .status-escalated { background-color: #9b59b6; color: white; }
    
    /* Header decoration */
    .dashboard-header {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(45deg, #FF3366, #FF9933);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar settings
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/8649/8649607.png", width=80)
st.sidebar.markdown("## Configuration")

# Groq API Key entry helper
api_key_input = st.sidebar.text_input(
    "Groq API Key", 
    value=os.getenv("GROQ_API_KEY", ""), 
    type="password",
    help="Enter your Groq API Key. If set in .env, it loads automatically."
)

if api_key_input:
    os.environ["GROQ_API_KEY"] = api_key_input

st.sidebar.markdown("---")
st.sidebar.markdown("""
### Agent Workflow
1. **Classify**: Categorizes sentiment (positive, negative, or safety/legal **crisis**).
2. **Draft / Alert**: Generates customized replies using brand guidelines, or fires internal alerts for crisis cases.
3. **Review**: Allows humans to edit, regenerate, or approve drafts.
""")

# Import LangGraph and review tools
try:
    from sample_reviews import SAMPLE_REVIEWS
    from graph import app_graph
    graph_available = True
except ImportError as e:
    st.error(f"Failed to import core modules: {e}")
    graph_available = False

# Initialize Session State
if "reviews" not in st.session_state and graph_available:
    # Build dictionary indexed by review ID
    st.session_state.reviews = {rev["id"]: {**rev, "sentiment": None, "draft_reply": None, "status": "New"} for rev in SAMPLE_REVIEWS}

st.markdown('<div class="dashboard-header">Review Agent Dashboard</div>', unsafe_allow_html=True)
st.write("An intelligent human-in-the-loop review orchestration system powered by **LangGraph**, **LangChain**, and **Llama-3.3 on Groq**.")

if not os.getenv("GROQ_API_KEY"):
    st.warning("⚠️ **Groq API Key is missing!** Please enter your `GROQ_API_KEY` in the sidebar or setup a `.env` file to process reviews.")

# Process functions
def process_review_with_graph(rev_id):
    if not os.getenv("GROQ_API_KEY"):
        st.error("API Key missing. Cannot run agent.")
        return
        
    review = st.session_state.reviews[rev_id]
    config = {"configurable": {"thread_id": rev_id}}
    initial_state = {
        "review_text": review["review_text"],
        "reviewer_name": review["reviewer_name"],
        "rating": review["rating"],
        "sentiment": None,
        "draft_reply": None,
        "status": "new"
    }
    
    with st.spinner(f"Agent processing review for {review['reviewer_name']}..."):
        try:
            final_state = app_graph.invoke(initial_state, config=config)
            st.session_state.reviews[rev_id].update({
                "sentiment": final_state.get("sentiment", "unknown"),
                "draft_reply": final_state.get("draft_reply", ""),
                "status": final_state.get("status", "pending_review")
            })
            st.success(f"Review by {review['reviewer_name']} processed!")
        except Exception as e:
            st.error(f"Error processing: {e}")

def process_all_reviews():
    for rev_id in st.session_state.reviews:
        if st.session_state.reviews[rev_id]["sentiment"] is None:
            process_review_with_graph(rev_id)

# Overview metrics
if graph_available:
    c1, c2, c3, c4 = st.columns(4)
    total_revs = len(st.session_state.reviews)
    processed_revs = sum(1 for r in st.session_state.reviews.values() if r["sentiment"] is not None)
    approved_revs = sum(1 for r in st.session_state.reviews.values() if r["status"] == "approved")
    escalated_revs = sum(1 for r in st.session_state.reviews.values() if r["status"] == "escalated")
    
    c1.metric("Total Reviews", total_revs)
    c2.metric("Processed", f"{processed_revs}/{total_revs}")
    c3.metric("Approved", approved_revs)
    c4.metric("Escalated (Crisis)", escalated_revs)
    
    # Process actions
    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        if st.button("🚀 Process All Reviews", use_container_width=True):
            process_all_reviews()
    with col_btn2:
        if st.button("🔄 Reset Session Data", use_container_width=False):
            st.session_state.reviews = {rev["id"]: {**rev, "sentiment": None, "draft_reply": None, "status": "New"} for rev in SAMPLE_REVIEWS}
            st.rerun()

    st.markdown("---")

    # Main dashboard split layout
    col_list, col_details = st.columns([2, 3])

    with col_list:
        st.subheader("📬 Reviews Queue")
        
        # Filter review status
        status_filter = st.selectbox("Filter by Status", ["All", "New", "Pending Review", "Approved", "Escalated"])
        
        selected_id = None
        
        # Display list
        for rev_id, review in st.session_state.reviews.items():
            # Check filter
            curr_status = review["status"].replace("_", " ").title()
            if status_filter != "All" and curr_status != status_filter:
                continue
                
            sentiment = review.get("sentiment") or "Unprocessed"
            badge_class = f"badge-{sentiment.lower() if sentiment else 'unknown'}"
            status_class = f"status-{review['status'].lower()}"
            
            # Highlight border if selected
            card_border = "border: 1px solid #FF5500;" if st.session_state.get("active_review_id") == rev_id else ""
            
            # Markup card
            st.markdown(f"""
            <div class="review-card" style="{card_border}">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <strong>{review['reviewer_name']}</strong>
                    <span>{"⭐" * review['rating']}</span>
                </div>
                <div style="font-size:0.9rem; color:#aaa; margin-bottom:8px; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;">
                    "{review['review_text']}"
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="badge {badge_class}">{sentiment.upper()}</span>
                    <span class="status-badge {status_class}">{review['status']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Select button
            if st.button(f"View Details for {review['reviewer_name']}", key=f"btn_{rev_id}", use_container_width=True):
                st.session_state.active_review_id = rev_id
                st.rerun()

    with col_details:
        st.subheader("🔍 Review & Response Console")
        
        active_id = st.session_state.get("active_review_id")
        if not active_id and st.session_state.reviews:
            # default to first one
            active_id = list(st.session_state.reviews.keys())[0]
            st.session_state.active_review_id = active_id
            
        if active_id:
            review = st.session_state.reviews[active_id]
            
            # Details Card
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); padding:20px; border-radius:12px; border:1px solid rgba(255,255,255,0.05); margin-bottom:20px;">
                <h4>{review['reviewer_name']}</h4>
                <p style="color:#aaa;">Rating: {"⭐" * review['rating']}</p>
                <blockquote style="border-left: 3px solid #FF5500; padding-left: 15px; margin: 15px 0; font-style: italic; color: #ddd;">
                    "{review['review_text']}"
                </blockquote>
            </div>
            """, unsafe_allow_html=True)
            
            # Check if processed
            if review["sentiment"] is None:
                st.info("This review has not been processed by the agent yet.")
                if st.button("⚡ Process with AI Agent", type="primary", use_container_width=True):
                    process_review_with_graph(active_id)
                    st.rerun()
            else:
                st.write(f"**Sentiment Classification:**")
                sentiment_badge_class = f"badge-{review['sentiment'].lower()}"
                st.markdown(f'<span class="badge {sentiment_badge_class}">{review["sentiment"].upper()}</span>', unsafe_allow_html=True)
                st.write("")
                
                # Check sentiment routing output
                if review["sentiment"] == "crisis":
                    st.error("🚨 **CRISIS DETECTED** - Auto Escalation Triggered")
                    st.text_area("Internal Crisis Alert Details", value=review["draft_reply"], height=200, disabled=True)
                    
                    c_col1, c_col2 = st.columns(2)
                    if c_col1.button("Resolve Case", key=f"resolve_{active_id}", use_container_width=True):
                        st.session_state.reviews[active_id]["status"] = "approved"
                        st.success("Escalated case marked as Resolved.")
                        st.rerun()
                    if c_col2.button("Dismiss Alert", key=f"dismiss_{active_id}", use_container_width=True):
                        st.session_state.reviews[active_id]["status"] = "rejected"
                        st.rerun()
                else:
                    st.write("**Draft Public Response:**")
                    draft_text = st.text_area("Edit response draft before approval:", value=review["draft_reply"], height=120, key=f"text_{active_id}")
                    
                    st.session_state.reviews[active_id]["draft_reply"] = draft_text
                    
                    col_act1, col_act2, col_act3 = st.columns(3)
                    
                    if col_act1.button("✅ Approve Draft", key=f"approve_{active_id}", type="primary", use_container_width=True):
                        st.session_state.reviews[active_id]["status"] = "approved"
                        st.success("Draft Response Approved and Saved!")
                        st.rerun()
                        
                    if col_act2.button("🔄 Reject & Regenerate", key=f"regen_{active_id}", use_container_width=True):
                        # Force regeneration by running graph again
                        process_review_with_graph(active_id)
                        st.rerun()
                        
                    if col_act3.button("⚠️ Escalate to Manager", key=f"escalate_{active_id}", use_container_width=True):
                        st.session_state.reviews[active_id]["status"] = "escalated"
                        st.session_state.reviews[active_id]["draft_reply"] = f"⚠️ MANUAL ESCALATION REQUIRED\nDetails: {review['review_text']}"
                        st.warning("Review marked for Manager Escalation.")
                        st.rerun()
        else:
            st.info("No reviews match the selected filter.")
else:
    st.error("Graph modules are missing. Make sure your dependencies are fully installed.")
