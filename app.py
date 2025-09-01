import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import random
from transformers import pipeline
import wikipedia
import os

# Configure page
st.set_page_config(
    page_title="CognoHeal - AI Health Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling and fixed bot-message text color
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #3b82f6 0%, #10b981 100%);
        padding: 2rem;
        border-radius: 1rem;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .chat-container {
        background: #f8fafc;
        padding: 1rem;
        border-radius: 1rem;
        border: 1px solid #e2e8f0;
        margin: 1rem 0;
    }
    .user-message {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        color: white;
        padding: 1rem;
        border-radius: 1rem 1rem 0.5rem 1rem;
        margin: 0.5rem 0;
        margin-left: 20%;
    }
    .bot-message {
        background: white;
        border: 1px solid #e2e8f0;
        padding: 1rem;
        border-radius: 1rem 1rem 1rem 0.5rem;
        margin: 0.5rem 0;
        margin-right: 20%;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #222 !important; /* FIX: dark text for visibility */
    }
    .alert-message {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        border-left: 4px solid #b91c1c;
    }
    .tip-message {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        border-left: 4px solid #047857;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin: 1rem 0;
    }
    .disease-card {
        background: white;
        padding: 1.5rem;
        border-radius: 1rem;
        border: 1px solid #e2e8f0;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    .disease-card:hover {
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        transform: translateY(-2px);
    }
    .quick-action {
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%);
        color: white;
        padding: 0.75rem 1.5rem;
        border-radius: 0.5rem;
        text-decoration: none;
        display: inline-block;
        margin: 0.25rem;
        transition: all 0.3s ease;
    }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I'm HealthBot, your AI health companion. I can help you with disease information, symptoms, and prevention tips. How can I assist you today?",
            "timestamp": datetime.now(),
            "type": "normal"
        }
    ]

if 'health_data' not in st.session_state:
    # Generate sample health data
    dates = [datetime.now() - timedelta(days=i) for i in range(30, 0, -1)]
    st.session_state.health_data = pd.DataFrame({
        'date': dates,
        'consultations': [random.randint(150, 300) for _ in range(30)],
        'emergency_calls': [random.randint(5, 25) for _ in range(30)],
        'preventive_care': [random.randint(50, 120) for _ in range(30)]
    })

# Load AI model
@st.cache_resource
def load_ai_model():
    try:
        return pipeline(
            "question-answering",
            model="distilbert-base-cased-distilled-squad",
            cache_dir="./hf_cache"
        )
    except:
        return None

# Health knowledge base
HEALTH_RESPONSES = {
    "covid": {
        "text": "COVID-19 is a respiratory illness caused by SARS-CoV-2. Common symptoms include fever, cough, fatigue, and loss of taste/smell. Prevention includes vaccination, mask-wearing, and good hygiene. Consult healthcare professionals for personalized advice.",
        "type": "normal"
    },
    "diabetes": {
        "text": "Diabetes is a condition where blood sugar levels are too high. Type 1 requires insulin, Type 2 can often be managed with diet and exercise. Symptoms include increased thirst, frequent urination, and fatigue. Regular monitoring and medical care are essential.",
        "type": "normal"
    },
    "hypertension": {
        "text": "High blood pressure is often called the 'silent killer' as it typically has no symptoms. It increases risk of heart disease and stroke. Management includes reducing sodium, regular exercise, maintaining healthy weight, and medication if prescribed.",
        "type": "normal"
    },
    "flu": {
        "text": "Influenza is a viral infection affecting the respiratory system. Symptoms include fever, body aches, cough, and fatigue. Annual vaccination is the best prevention. Rest, fluids, and antiviral medications can help if taken early.",
        "type": "normal"
    },
    "heart disease": {
        "text": "Heart disease encompasses various conditions affecting the heart. Risk factors include high cholesterol, high blood pressure, smoking, and diabetes. Prevention includes healthy diet, regular exercise, and avoiding tobacco.",
        "type": "normal"
    },
    "prevention": {
        "text": "Key disease prevention strategies include: regular exercise, balanced nutrition, adequate sleep, stress management, regular health screenings, vaccinations, good hygiene, and avoiding tobacco and excessive alcohol.",
        "type": "tip"
    }
}

def get_health_response(message):
    """Get AI response for health queries"""
    message_lower = message.lower()
    
    # Check for emergency keywords
    emergency_keywords = ["emergency", "severe pain", "heart attack", "stroke", "difficulty breathing"]
    if any(keyword in message_lower for keyword in emergency_keywords):
        return {
            "text": "⚠️ This sounds like a medical emergency. Please call emergency services (911 in the US) or go to your nearest emergency room immediately. I cannot provide emergency medical care.",
            "type": "alert"
        }
    
    # Check knowledge base
    for keyword, response in HEALTH_RESPONSES.items():
        if keyword in message_lower:
            return response
    
    # Check for symptoms
    if any(word in message_lower for word in ["symptom", "pain", "fever", "cough"]):
        return {
            "text": "💡 While I can provide general health information, symptoms can have many causes. It's important to consult with a healthcare professional for proper diagnosis and treatment. Would you like information about a specific condition?",
            "type": "tip"
        }
    
    # Try Wikipedia search
    try:
        summary = wikipedia.summary(message, sentences=2)
        return {"text": summary, "type": "normal"}
    except:
        pass
    
    # Use AI model if available
    qa_model = load_ai_model()
    if qa_model:
        context = """
        Common diseases include diabetes, cancer, hypertension, asthma, tuberculosis, malaria, 
        and infections. Preventive health includes vaccines, exercise, balanced diet, hygiene, 
        and mental well-being. Always consult healthcare professionals for medical advice.
        """
        try:
            result = qa_model(question=message, context=context)
            return {"text": result["answer"], "type": "normal"}
        except:
            pass
    
    # Default response
    return {
        "text": "I understand you're asking about health-related topics. I can provide information about common diseases, prevention tips, and general wellness advice. Try asking about specific conditions like diabetes, heart disease, flu, or prevention strategies. Remember, always consult healthcare professionals for medical advice.",
        "type": "normal"
    }

# Sidebar Navigation
st.sidebar.markdown("""
<div style="text-align: center; padding: 1rem;">
    <h2 style="color: #3b82f6;">🏥 CognoHeal</h2>
    <p style="color: #64748b;">AI-Powered Health Assistant</p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.selectbox("Navigate", ["🤖 AI Assistant", "📊 Health Dashboard", "📚 Disease Info"])

# Main header
st.markdown("""
<div class="main-header">
    <h1>🏥 CognoHeal - AI Health Assistant</h1>
    <p>Empowering communities with AI-driven health information and disease awareness</p>
</div>
""", unsafe_allow_html=True)

if page == "🤖 AI Assistant":
    st.header("💬 Chat with HealthBot")
    
    # Quick action buttons
    st.markdown("**Quick Questions:**")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🫀 Diabetes Info"):
            st.session_state.quick_question = "Tell me about diabetes"
    with col2:
        if st.button("🛡️ Prevention Tips"):
            st.session_state.quick_question = "How to prevent diseases?"
    with col3:
        if st.button("⚠️ COVID-19"):
            st.session_state.quick_question = "COVID-19 symptoms and prevention"
    with col4:
        if st.button("🧠 Mental Health"):
            st.session_state.quick_question = "Mental health tips"
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display chat messages
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    <strong>You:</strong> {message["content"]}<br>
                    <small>{message["timestamp"].strftime("%H:%M")}</small>
                </div>
                """, unsafe_allow_html=True)
            else:
                message_class = f"{message.get('type', 'normal')}-message" if message.get('type') in ['alert', 'tip'] else "bot-message"
                st.markdown(f"""
                <div class="{message_class}">
                    <strong>🤖 HealthBot:</strong> {message["content"]}<br>
                    <small>{message["timestamp"].strftime("%H:%M")}</small>
                </div>
                """, unsafe_allow_html=True)
    
    # Chat input
    user_input = st.chat_input("Ask about symptoms, diseases, or health tips...")
    
    # Handle quick questions
    if 'quick_question' in st.session_state:
        user_input = st.session_state.quick_question
        del st.session_state.quick_question
    
    if user_input:
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now()
        })
        
        # Show typing indicator
        with st.spinner("HealthBot is thinking..."):
            time.sleep(1)  # Simulate thinking time
            
            # Get AI response
            response = get_health_response(user_input)
            
            # Add bot response
            st.session_state.messages.append({
                "role": "assistant",
                "content": response["text"],
                "timestamp": datetime.now(),
                "type": response["type"]
            })
        
        st.rerun()

elif page == "📊 Health Dashboard":
    st.header("📊 Public Health Dashboard")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Active Cases", "2,847", "-156 from yesterday", delta_color="inverse")
    with col2:
        st.metric("Recovered", "45,321", "+423 from yesterday")
    with col3:
        st.metric("Vaccinated", "156,789", "+1,234 from yesterday")
    with col4:
        st.metric("Prevention Score", "87%", "+3% this week")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Daily Health Consultations")
        fig = px.line(st.session_state.health_data, x='date', y='consultations',
                     title="Health Consultations Over Time")
        fig.update_traces(line_color='#3b82f6')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🚨 Emergency Response")
        fig = px.bar(st.session_state.health_data.tail(7), x='date', y='emergency_calls',
                    title="Emergency Calls (Last 7 Days)")
        fig.update_traces(marker_color='#ef4444')
        st.plotly_chart(fig, use_container_width=True)
    
    # Health alerts
    st.subheader("🔔 Health Alerts")
    
    alerts = [
        {"type": "info", "message": "Flu vaccination campaign starting next week"},
        {"type": "warning", "message": "Air quality index is moderate in downtown area"},
        {"type": "success", "message": "New mental health support center opened"}
    ]
    
    for alert in alerts:
        color = {"info": "#3b82f6", "warning": "#f59e0b", "success": "#10b981"}[alert["type"]]
        st.markdown(f"""
        <div style="background: {color}20; border-left: 4px solid {color}; padding: 1rem; margin: 0.5rem 0; border-radius: 0.5rem;">
            {alert["message"]}
        </div>
        """, unsafe_allow_html=True)

elif page == "📚 Disease Info":
    st.header("📚 Disease Information Hub")
    
    # Search functionality
    search_term = st.text_input("🔍 Search for a disease or condition:", placeholder="e.g., diabetes, heart disease, covid")
    
    # Disease categories
    st.subheader("Browse by Category")
    
    diseases = {
        "🫀 Cardiovascular": [
            {"name": "Heart Disease", "prevalence": "High", "severity": "Severe"},
            {"name": "Hypertension", "prevalence": "Very High", "severity": "Moderate"},
            {"name": "Stroke", "prevalence": "Moderate", "severity": "Severe"}
        ],
        "🍯 Metabolic": [
            {"name": "Diabetes Type 2", "prevalence": "High", "severity": "Moderate"},
            {"name": "Obesity", "prevalence": "Very High", "severity": "Moderate"},
            {"name": "Thyroid Disorders", "prevalence": "Moderate", "severity": "Low"}
        ],
        "🦠 Infectious": [
            {"name": "COVID-19", "prevalence": "High", "severity": "Variable"},
            {"name": "Influenza", "prevalence": "High", "severity": "Low"},
            {"name": "Tuberculosis", "prevalence": "Moderate", "severity": "High"}
        ],
        "🧠 Mental Health": [
            {"name": "Depression", "prevalence": "High", "severity": "Moderate"},
            {"name": "Anxiety Disorders", "prevalence": "Very High", "severity": "Moderate"},
            {"name": "PTSD", "prevalence": "Moderate", "severity": "High"}
        ]
    }
    
    for category, disease_list in diseases.items():
        with st.expander(category):
            for disease in disease_list:
                if not search_term or search_term.lower() in disease["name"].lower():
                    severity_color = {"Low": "#10b981", "Moderate": "#f59e0b", "High": "#ef4444", "Severe": "#dc2626", "Variable": "#8b5cf6"}
                    prevalence_color = {"Low": "#10b981", "Moderate": "#f59e0b", "High": "#ef4444", "Very High": "#dc2626"}
                    
                    st.markdown(f"""
                    <div class="disease-card">
                        <h4>{disease["name"]}</h4>
                        <div style="display: flex; gap: 1rem; margin: 0.5rem 0;">
                            <span style="background: {prevalence_color[disease['prevalence']]}20; color: {prevalence_color[disease['prevalence']]}; padding: 0.25rem 0.5rem; border-radius: 0.25rem; font-size: 0.8rem;">
                                Prevalence: {disease["prevalence"]}
                            </span>
                            <span style="background: {severity_color[disease['severity']]}20; color: {severity_color[disease['severity']]}; padding: 0.25rem 0.5rem; border-radius: 0.25rem; font-size: 0.8rem;">
                                Severity: {disease["severity"]}
                            </span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 2rem;">
    <p><strong>Disclaimer:</strong> This AI assistant provides general health information for educational purposes only. 
    Always consult qualified healthcare professionals for medical advice, diagnosis, or treatment.</p>
    <p>© 2024 CognoHeal. Advancing public health through AI innovation.</p>
</div>
""", unsafe_allow_html=True)