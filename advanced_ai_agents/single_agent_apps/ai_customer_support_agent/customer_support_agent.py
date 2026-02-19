import streamlit as st
import google.generativeai as genai
from mem0 import Memory
import os
import json
from datetime import datetime, timedelta

# Set up the Streamlit App
st.title("AI Customer Support Agent with Memory 🛒")
st.caption("Chat with a customer support assistant who remembers your past interactions - Powered by Free Gemini AI")

# Set the Gemini API key
gemini_api_key = st.text_input("Enter Google Gemini API Key (Free)", type="password")
st.caption("Get your free API key at: https://aistudio.google.com/app/apikey")

if gemini_api_key:
    genai.configure(api_key=gemini_api_key)

    class CustomerSupportAIAgent:
        def __init__(self):
            # Initialize Mem0 with in-memory Qdrant and Hugging Face embeddings (free, no API key needed)
            config = {
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "collection_name": "customer_support",
                        "embedding_model_dims": 384,
                        "on_disk": False,  # Use in-memory mode
                    }
                },
                "llm": {
                    "provider": "litellm",
                    "config": {
                        "model": "gemini/gemini-1.5-flash-8b",
                        "api_key": gemini_api_key,
                    }
                },
                "embedder": {
                    "provider": "huggingface",
                    "config": {
                        "model": "sentence-transformers/all-MiniLM-L6-v2",
                    }
                },
            }
            try:
                self.memory = Memory.from_config(config)
                st.success("✅ Memory system initialized successfully!")
            except Exception as e:
                st.error(f"Failed to initialize memory: {e}")
                st.info(f"Error details: {str(e)}")
                st.stop()

            # Initialize Gemini model (free tier - using 1.5-flash-8b for higher rate limits)
            self.model = genai.GenerativeModel('gemini-1.5-flash-8b')
            self.app_id = "customer-support"

        def handle_query(self, query, user_id=None):
            try:
                # Search for relevant memories
                relevant_memories = self.memory.search(query=query, user_id=user_id)
                
                # Build context from relevant memories
                context = "Relevant past information:\n"
                if relevant_memories and "results" in relevant_memories:
                    for memory in relevant_memories["results"]:
                        if "memory" in memory:
                            context += f"- {memory['memory']}\n"

                # Create system prompt
                system_prompt = """You are a friendly and helpful customer support AI agent for TechGadgets.com, an online electronics store.

Your responsibilities:
- Answer customer questions about orders, products, and services
- Help track shipments and resolve issues
- Provide product recommendations
- Maintain a professional yet friendly tone

Use the provided context about the customer's history to personalize your responses."""

                # Generate response using Gemini
                full_prompt = f"{system_prompt}\n\n{context}\n\nCustomer: {query}\n\nSupport Agent:"
                
                response = self.model.generate_content(full_prompt)
                answer = response.text

                # Add the query and answer to memory
                self.memory.add(query, user_id=user_id, metadata={"app_id": self.app_id, "role": "user"})
                self.memory.add(answer, user_id=user_id, metadata={"app_id": self.app_id, "role": "assistant"})

                return answer
            except Exception as e:
                st.error(f"An error occurred while handling the query: {e}")
                return "Sorry, I encountered an error. Please try again later."

        def get_memories(self, user_id=None):
            try:
                return self.memory.get_all(user_id=user_id)
            except Exception as e:
                st.error(f"Failed to retrieve memories: {e}")
                return None

        def generate_synthetic_data(self, user_id: str) -> dict | None:
            try:
                today = datetime.now()
                order_date = (today - timedelta(days=10)).strftime("%B %d, %Y")
                expected_delivery = (today + timedelta(days=2)).strftime("%B %d, %Y")

                prompt = f"""Generate a detailed customer profile and order history for a TechGadgets.com customer with ID {user_id}. Include:
1. Customer name and basic info
2. A recent order of a high-end electronic device (placed on {order_date}, to be delivered by {expected_delivery})
3. Order details (product, price, order number)
4. Customer's shipping address
5. 2-3 previous orders from the past year
6. 2-3 customer service interactions related to these orders
7. Any preferences or patterns in their shopping behavior

IMPORTANT: Respond ONLY with valid JSON. No markdown, no code blocks, just raw JSON.

Example format:
{{
  "customer_name": "John Doe",
  "email": "john@example.com",
  "current_order": {{"product": "...", "price": "...", "order_number": "..."}},
  "shipping_address": "...",
  "previous_orders": [...],
  "support_interactions": [...],
  "preferences": "..."
}}"""

                response = self.model.generate_content(prompt)
                response_text = response.text.strip()
                
                # Clean up response (remove markdown code blocks if present)
                if response_text.startswith("```json"):
                    response_text = response_text.replace("```json", "").replace("```", "").strip()
                elif response_text.startswith("```"):
                    response_text = response_text.replace("```", "").strip()

                customer_data = json.loads(response_text)

                # Add generated data to memory
                for key, value in customer_data.items():
                    if isinstance(value, list):
                        for item in value:
                            self.memory.add(
                                json.dumps(item), 
                                user_id=user_id, 
                                metadata={"app_id": self.app_id, "role": "system"}
                            )
                    else:
                        self.memory.add(
                            f"{key}: {json.dumps(value)}", 
                            user_id=user_id, 
                            metadata={"app_id": self.app_id, "role": "system"}
                        )

                return customer_data
            except json.JSONDecodeError as e:
                st.error(f"Failed to parse JSON response: {e}")
                st.error(f"Response was: {response_text[:500]}")
                return None
            except Exception as e:
                st.error(f"Failed to generate synthetic data: {e}")
                return None

    # Initialize the CustomerSupportAIAgent
    if 'support_agent' not in st.session_state:
        st.session_state.support_agent = CustomerSupportAIAgent()
    
    support_agent = st.session_state.support_agent

    # Sidebar for customer ID and memory view
    st.sidebar.title("Customer Portal")
    st.sidebar.markdown("---")
    
    previous_customer_id = st.session_state.get("previous_customer_id", None)
    customer_id = st.sidebar.text_input("🆔 Enter your Customer ID", placeholder="e.g., CUST001")

    if customer_id != previous_customer_id:
        st.session_state.messages = []
        st.session_state.previous_customer_id = customer_id
        st.session_state.customer_data = None

    # Add button to generate synthetic data
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎭 Demo Features")
    
    if st.sidebar.button("🔄 Generate Demo Customer Data", use_container_width=True):
        if customer_id:
            with st.spinner("🤖 Generating realistic customer profile..."):
                st.session_state.customer_data = support_agent.generate_synthetic_data(customer_id)
            if st.session_state.customer_data:
                st.sidebar.success("✅ Demo data generated! Try asking about your orders.")
            else:
                st.sidebar.error("❌ Failed to generate data.")
        else:
            st.sidebar.warning("⚠️ Please enter a customer ID first.")

    if st.sidebar.button("👤 View Customer Profile", use_container_width=True):
        if st.session_state.get('customer_data'):
            st.sidebar.json(st.session_state.customer_data)
        else:
            st.sidebar.info("💡 Generate demo data first to see customer profile.")

    if st.sidebar.button("🧠 View Memory Store", use_container_width=True):
        if customer_id:
            memories = support_agent.get_memories(user_id=customer_id)
            if memories and "results" in memories:
                st.sidebar.write(f"**Memory for customer {customer_id}:**")
                for idx, memory in enumerate(memories["results"], 1):
                    if "memory" in memory:
                        st.sidebar.text(f"{idx}. {memory['memory'][:100]}...")
            else:
                st.sidebar.info("💡 No memories yet. Start chatting to build memory!")
        else:
            st.sidebar.warning("⚠️ Enter a customer ID first.")

    # Sample questions
    st.sidebar.markdown("---")
    st.sidebar.subheader("💬 Sample Questions")
    st.sidebar.markdown("""
    - Where is my order?
    - What products have I ordered before?
    - Can you recommend a laptop?
    - I need to update my shipping address
    - What's my order history?
    """)

    # Initialize the chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display the chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    query = st.chat_input("💬 How can I assist you today?")

    if query and customer_id:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Generate and display response
        with st.spinner("🤔 Thinking..."):
            answer = support_agent.handle_query(query, user_id=customer_id)

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

    elif query and not customer_id:
        st.error("⚠️ Please enter a customer ID in the sidebar to start chatting.")

else:
    st.info("👆 Please enter your Google Gemini API key above to get started.")
    st.markdown("""
    ### 🚀 Quick Start Guide:
    
    1. **Get Free API Key**: Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
    2. **Enter API Key**: Paste it in the field above
    3. **Enter Customer ID**: Use any ID (e.g., CUST001) in the sidebar
    4. **Generate Demo Data**: Click the button to create a fake customer profile
    5. **Start Chatting**: Ask questions about orders, products, etc.
    
    ### 📦 Required Packages:
    ```
    pip install streamlit google-generativeai mem0ai chromadb
    ```
    """)
