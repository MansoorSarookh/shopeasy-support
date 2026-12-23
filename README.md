# ShopEasy Customer Support Chatbot

A RAG chatbot built with Streamlit, sentence-transformers, FAISS and Groq.

## Run locally
1. pip install -r requirements.txt
2. Create .streamlit/secrets.toml containing: GROQ_API_KEY = "your-key"
3. streamlit run app.py

## Deploy
Deploy app.py on Streamlit Community Cloud and add GROQ_API_KEY under Secrets.

## Note
Use sample data only. Anyone who knows an order ID can view that order's details.
