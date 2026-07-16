# 🤖 Review Management AI Agent

An intelligent, production-ready, human-in-the-loop review orchestration system built using **LangGraph**, **LangChain**, and **Llama 3.3 (hosted on Groq)**.

## 📌 Problem Statement
Local businesses and customer service teams often struggle to manage incoming reviews across multiple platforms (e.g., Google Maps, Yelp, TripAdvisor). Key challenges include:
1. **Response Speed**: Negative reviews go unaddressed for too long, damaging reputation.
2. **Quality & Brand Consistency**: Replies drafted by agents may sound inconsistent or contain prohibited promises (e.g., promising refunds/financial compensation prematurely).
3. **Escalation**: Health, safety, or legal threats (e.g., food poisoning, injury lawsuits) are misclassified and public comments are posted instead of routing to internal legal teams.

This project solves this by automatically **classifying** reviews, **drafting public replies** using brand voice constraints, and **escalating crisis-level** comments to internal channels, all managed via a **human-in-the-loop approval workflow**.

---

## 🏗️ Architecture & Flow

```
[New Review Submission]
         │
         ▼
┌────────────────────────────────┐
│   Node: classify_review        │  ◄── (Uses Llama 3.3 to classify sentiment)
└────────────────┬───────────────┘
                 │
                 ├─► Sentiment = 'positive' or 'negative'
                 │   │
                 │   ▼
                 │ ┌────────────────────────────────┐
                 │ │   Node: draft_reply            │  ◄── (Adheres to brand_voice.txt)
                 │ └────────────────────────────────┘
                 │
                 └─► Sentiment = 'crisis'
                     │
                     ▼
                   ┌────────────────────────────────┐
                   │   Node: crisis_alert           │  ◄── (Produces internal warning details)
                   └────────────────────────────────┘
```

1. **State Management**: LangGraph manages the state (`ReviewState`) which holds the review metadata, rating, sentiment, draft response, and approval status.
2. **Conditional Router**: Dynamically routes reviews based on sentiment. Crisis-level reviews bypass public replies and directly generate internal alert structures.
3. **InMemorySaver Checkpointing**: Every step is checkpointed locally, enabling full traceability and state persistence for human review.

---

## 🎭 LangChain vs. LangGraph: Different Roles
A common question in LLM application design is when to use LangChain vs. LangGraph. Here is how they complement each other in this project:

| Feature / Role | **LangChain** | **LangGraph** |
| :--- | :--- | :--- |
| **Primary Purpose** | **Component & LLM Interaction** | **Workflow Orchestration & Loops** |
| **Responsibility** | Parsing LLM outputs, formatting chat prompts, managing structured schemas, and invoking models. | Controlling flow logic, state persistence (checkpointing), conditional routing (edges), and state updates. |
| **In this Project** | Used inside nodes (`nodes.py`) to connect ChatGroq to prompt templates and enforce the JSON classification structure. | Defines the StateGraph (`graph.py`) to run `classify` -> `route` -> `draft` / `crisis_alert` in a deterministic, robust graph. |

---

## 🚀 Setup & Execution

### 1. Prerequisites
- Python 3.9+
- Groq API Key (Sign up for a free tier at [Groq Console](https://console.groq.com/))

### 2. Installation
Clone this repository and navigate to the project directory:
```bash
cd review-agent
python -m pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file in the root of the project (template provided in `.env`):
```env
GROQ_API_KEY=your_actual_groq_api_key
```

### 4. Running tests (CLI)
You can run the graph logic on synthetic reviews via the CLI command:
```bash
python graph.py
```

### 5. Running the Streamlit Dashboard
Launch the visual Human-in-the-Loop review management dashboard:
```bash
streamlit run app.py
```

---

## 🔮 Production Readiness & Future Scaling
To scale this agent to enterprise-level production, we recommend the following enhancements:
- **LLM Selection**: Upgrade from free-tier Groq Llama-3.3 to specialized enterprise LLMs (like Claude 3.5 Sonnet or GPT-4o) for higher reliability, lower latency, and support for high throughput rates.
- **Auto-Scraping**: Replace the synthetic reviews with live scraping integrations (e.g., using official Google Business Profile API, Yelp Fusion API, or webhook listeners).
- **Interactive Approval Channels**: Instead of a standalone web dashboard, plug the human approval state directly into team collaboration tools like **Slack** (via Slack Block Kit Interactive messages) or **Microsoft Teams** so agents can click "Approve" directly inside chat channels.
