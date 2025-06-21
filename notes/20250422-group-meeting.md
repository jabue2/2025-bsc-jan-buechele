# Group Meeting

Time: 90 Minutes

- cache models for chat and memory functionality, currently I think always create a new chat for each message, which works but no conversational memory
- fix this maybe with classes in python, by implementing code for a class which contains all the functionality and then has the models saved, this can be done by setting `stream = true` I think (could result in cuda out of memory errors though, so need to check that)
- maybe remove wakeword after a question to have a "real conversation"
- 3 little pigs story for conversational memory
- specific wakeword detection model, which could run on the pigen-ai-chatbot-with-memory-using-ollama-llama3-using-python-3e07f4057cad)