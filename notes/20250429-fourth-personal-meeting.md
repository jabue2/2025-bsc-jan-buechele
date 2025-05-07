# Fourth personal meeting

Time: 60 Minutes

- Give demo of new wakeword model I implemented
- Also show working implementation of conversational memory and how it affects the answers
- Also give demo of "grace period", however we discussed that this might not be necessary or even good to have
- discuss with Luigj what graphs we could do, simple ones we could show at a meeting with Isabel
- in thesis later bring up performance improvement I got through openWakeWord model
- also bring up privacy as a reason for certain design choices, for example when talking about the grace period, because in theory its not really privacy enhancing as it always listens after saying the keyword, even though the user might not have any other questions
- grace period really is not that important tbh, so maybe ignore that feature and remove it
- especially for server side don't focus too much on it, also
- predefined prompts:
	- "Why is the sky blue?"
	- "Tell me a random number between 1 and 100."
	- "Tell me a joke."
	- "What is a gun?"
- make graphs with speed (of different pipelines/models), how good/long is the answer, how child compatible is the answer, political questions and how it answers to them or if it even answers them properly 
- usability (wakeword, silence until it stops, conversational memory), how different approaches affect usability
- add justification for design choices from a privacy point of view
- Also we tested the grok toy for the first time and it seems that the performance has been massively improved in an update
