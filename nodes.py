import os
from typing import Dict, Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# Define Pydantic schema for classification
class ReviewClassification(BaseModel):
    sentiment: str = Field(
        ..., 
        description="Sentiment of the review. Must be exactly 'positive', 'negative', or 'crisis'."
    )
    explanation: str = Field(
        ...,
        description="A brief explanation of why this sentiment was chosen."
    )

def get_llm():
    """Helper to initialize the Groq LLM."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set. Please set it in your environment or a .env file.")
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        api_key=api_key
    )

def classify_review(state: Dict[str, Any]) -> Dict[str, Any]:
    """Classifies the review text as positive, negative, or crisis."""
    review_text = state.get("review_text", "")
    reviewer_name = state.get("reviewer_name", "Valued Customer")
    rating = state.get("rating", 3)
    
    try:
        llm = get_llm()
        
        # We will use structural instructions in the prompt to ensure the output is reliable.
        parser = JsonOutputParser(pydantic_object=ReviewClassification)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert review classifier. Your job is to classify reviews into one of three sentiments:\n"
                "1. 'positive': The customer had a good experience, expressed satisfaction, or left a 4-5 star rating with positive comments.\n"
                "2. 'negative': The customer had a bad experience, complained about service, wait times, staff, food quality, or left a low rating, BUT without safety/health/legal issues.\n"
                "3. 'crisis': The review mentions safety hazards, physical injury, health violations, food poisoning, legal threats (suing, lawyers, courts), or fraud/scam allegations.\n\n"
                "You must return your output strictly in JSON matching this schema:\n{format_instructions}"
            )),
            ("user", "Reviewer: {reviewer_name}\nRating: {rating}\nReview Content: {review_text}")
        ])
        
        chain = prompt | llm | parser
        result = chain.invoke({
            "reviewer_name": reviewer_name,
            "rating": rating,
            "review_text": review_text,
            "format_instructions": parser.get_format_instructions()
        })
        
        sentiment = result.get("sentiment", "negative").lower().strip()
        if sentiment not in ["positive", "negative", "crisis"]:
            sentiment = "negative" # default fallback
            
        return {
            "sentiment": sentiment,
            "status": "pending_review"
        }
        
    except Exception as e:
        # Robust error handling: fallback to human escalation instead of crashing
        print(f"Error in classify_review: {e}")
        return {
            "sentiment": "unknown",
            "status": "needs_human_review",
            "draft_reply": f"SYSTEM ERROR: Failed to classify review automatically. Details: {str(e)}"
        }

def draft_reply(state: Dict[str, Any]) -> Dict[str, Any]:
    """Drafts a public reply adhering to the brand voice and tone guidelines."""
    review_text = state.get("review_text", "")
    reviewer_name = state.get("reviewer_name", "Valued Customer")
    sentiment = state.get("sentiment", "negative")
    
    # Read brand voice guidelines
    brand_voice_path = os.path.join(os.path.dirname(__file__), "brand_voice.txt")
    if os.path.exists(brand_voice_path):
        with open(brand_voice_path, "r", encoding="utf-8") as f:
            brand_voice = f.read()
    else:
        brand_voice = "Be professional, polite, and helpful."

    try:
        llm = get_llm()
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a helpful customer relations assistant. Your job is to write a draft reply to a customer review.\n"
                "You must strictly adhere to the following Brand Voice guidelines:\n\n"
                "{brand_voice}\n\n"
                "STRICTLY FORBIDDEN: Do not mention or offer refunds, vouchers, discounts, free items, or any financial compensation.\n"
                "Keep the final output under 60 words."
            )),
            ("user", "Reviewer Name: {reviewer_name}\nSentiment: {sentiment}\nReview Text: {review_text}\n\nDraft a suitable response:")
        ])
        
        # Higher temperature for slight natural variation, but still structured
        llm.temperature = 0.5
        chain = prompt | llm
        
        response = chain.invoke({
            "brand_voice": brand_voice,
            "reviewer_name": reviewer_name,
            "sentiment": sentiment,
            "review_text": review_text
        })
        
        reply = response.content.strip()
        # strip quotes if LLM added them
        if reply.startswith('"') and reply.endswith('"'):
            reply = reply[1:-1].strip()
            
        return {
            "draft_reply": reply,
            "status": "pending_review"
        }
        
    except Exception as e:
        print(f"Error in draft_reply: {e}")
        return {
            "draft_reply": f"SYSTEM ERROR: Failed to generate draft response. Details: {str(e)}",
            "status": "needs_human_review"
        }

def crisis_alert(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generates an internal alert message for a crisis-level review."""
    reviewer_name = state.get("reviewer_name", "Valued Customer")
    rating = state.get("rating", 1)
    review_text = state.get("review_text", "")
    
    alert_msg = (
        "⚠️ CRITICAL CRISIS ALERT (INTERNAL ONLY)\n"
        f"Reviewer: {reviewer_name} | Rating: {rating}/5 Stars\n"
        f"Details: \"{review_text}\"\n\n"
        "ACTION REQUIRED:\n"
        "- This review involves legal/safety/health issues.\n"
        "- Do NOT post any public response yet.\n"
        "- The case has been escalated to Legal & Customer Experience Operations.\n"
        "- Contact the customer directly via phone/email to resolve privately."
    )
    
    return {
        "draft_reply": alert_msg,
        "status": "escalated"
    }
