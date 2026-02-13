import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

## LangSmith Tracking
os.environ['LANGCHAIN_API_KEY'] = os.getenv('lang_chain_api_key')
os.environ['LANGCHAIN_TRACING_V2'] = "true"
os.environ['LANGCHAIN_PROJECT'] = "Simple Q&A Chatbot with Gemini"

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please provide concise and accurate responses."),
        ("user", "Question: {question}")
    ]
)

def generate_response(question, api_key, model_name, temperature, max_tokens):
    # Initialize the LLM with user-defined parameters
    llm = ChatGoogleGenerativeAI(
        model=model_name, 
        google_api_key=api_key,
        temperature=temperature,
        max_output_tokens=max_tokens
    )
    
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    
    answer = chain.invoke({'question': question})
    return answer

### Streamlit UI
st.title("Advanced Q&A Chatbot with Gemini")
st.sidebar.title("Settings")

# API Key Input
# We check if it's in .env first, otherwise ask user
env_key = os.getenv('gemini_chatbot_api_key')
api_key_input = st.sidebar.text_input("Enter your Gemini API key", type="password", value=env_key if env_key else "")

# Dropdown TO SELECT MODELS (Updated to correct API IDs)
llm_option = st.sidebar.selectbox(
    "Select a Gemini model",
    ["gemini-2.5-flash"]
)

# Adjust parameters
temp_val = st.sidebar.slider('Temperature', min_value=0.0, max_value=1.0, value=0.7)
max_tkn = st.sidebar.slider('Max Tokens', min_value=50, max_value=1000, value=850)

# Main interface
st.write("Go ahead, ask any question:")
user_input = st.text_input("You:", placeholder="Type your question here...")

if st.button("Generate"):
    if user_input and api_key_input:
        with st.spinner("Thinking..."):
            try:
                response = generate_response(user_input, api_key_input, llm_option, temp_val, max_tkn)
                st.markdown("### Response:")
                st.write(response)
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please provide both a question and an API key.")