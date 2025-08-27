# app.py

from flask import Flask, render_template, request, jsonify
from groq import Groq
import json
import os
from dotenv import load_dotenv # Import the library

load_dotenv() # Load environment variables from .env file

# --- Configuration ---
app = Flask(__name__)
# The client will now automatically look for the GROQ_API_KEY 
# loaded from your .env file.
client = Groq()

# --- Database ---
def load_legal_cases():
    """Loads the legal case database from a JSON file."""
    try:
        # --- FIX: Make the file path absolute ---
        # This finds the directory the app.py script is in
        dir_path = os.path.dirname(os.path.realpath(__file__))
        # This joins that directory path with the filename
        json_path = os.path.join(dir_path, 'legal_cases.json')
        with open(json_path, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading legal_cases.json: {e}")
        return []

def search_cases(query):
    """Performs a simple keyword search on the legal case database."""
    cases = load_legal_cases()
    results = [
        case for case in cases 
        if query.lower() in case['case_summary'].lower() or 
           query.lower() in case['case_title'].lower()
    ]
    return results

# --- Groq Integration ---
def get_llm_response(query, context=""):
    """Gets a response from the Groq API."""
    try:
        messages = [
            {
                "role": "system",
                "content": "You are a helpful legal assistant. Based on the provided legal context, answer the user's query."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuery: {query}"
            }
        ]
        
        response = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=messages,
            max_tokens=250,
            n=1,
            stop=None,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error calling Groq API: {e}")
        return "I'm sorry, I'm having trouble connecting to my knowledge base. Please try again later."

# --- Flask Routes ---
@app.route('/')
def index():
    """Renders the main chatbot interface."""
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    """Handles user queries, searches the database, and gets a response from the LLM."""
    user_query = request.json.get('query')
    if not user_query:
        return jsonify({'error': 'No query provided'}), 400

    search_results = search_cases(user_query)
    context = "\n".join([f"Case: {res['case_title']}\nSummary: {res['case_summary']}" for res in search_results]) if search_results else "No relevant cases found."
    response = get_llm_response(user_query, context)
    
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True)
