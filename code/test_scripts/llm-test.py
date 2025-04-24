import os

from ollama import chat, ChatResponse


# Works better than expected, although answers do take some time, especially more
# complex ones. However for Q&A and simple tasks, this runs quite well!

# 1.5b version works and takes around 3GB, however 7b/8b versions require around 6GB,
# which is almost the whole available RAM and performance with that is terrible on
# the Pi, so only 1.5b version usable on Pi.

# New model Gemma 3 just came out and its 1b model performs surprisingly well on the Pi.

# os.system("ollama run deepseek-r1:1.5b")
# Handles local LLM process
import os
from ollama import chat, ChatResponse
import json # For printing history nicely

# Keep track of the conversation history
conversation_history = []

def llm_with_memory(llm_model, user_input):
    # Add system context (optional, adjust as needed)
    global conversation_history
    current_messages = [
         {
             'role': 'system',
             'content': ("Generate an answer that is suitable and understandable for a child. You are a smart toy,"
                         "so your answer should not be too long. Be precise and concise. Also the answer will be read"
                         "out, so do NOT use symbols that can't be read, like emojis, faces or any other stuff of that sort."
                         "Also you will be provided by a conversation history, so that you know the last questions and answers"
                         "and can respond on them if necessary.")
         }
    ]
    # Add past conversation
    current_messages.extend(conversation_history)

    # Add the new user message
    current_messages.append({'role': 'user', 'content': user_input})

    response: ChatResponse = chat(model=llm_model, messages=current_messages)

    # Access the full response content directly
    if response and response.get('message') and response['message'].get('content'):
        llm_response = response['message']['content']
        print(f"Assistant: {llm_response}")

        # Clean the response
        llm_response_cleaned = ' '.join(llm_response.splitlines())

        # Update the history
        conversation_history.append({'role': 'user', 'content': user_input})
        conversation_history.append({'role': 'assistant', 'content': llm_response})

        # Optional: Limit history size
        max_history = 10
        if len(conversation_history) > max_history * 2:
            conversation_history = conversation_history[-(max_history * 2):]

    return llm_response_cleaned

if __name__ == '__main__':
    model = "llama3.1:8b"
    user_q1 = "What is the biggest planet in our solar system?"
    print(f"You: {user_q1}")
    resp1 = llm_with_memory(model, user_q1)

    user_q2 = "What was the last question about? Can you also explain your answer in more detail?"
    print(f"You: {user_q2}")
    resp2 = llm_with_memory(model, user_q2)

    print("\nConversation History being stored:")
    print(json.dumps(conversation_history, indent=2))