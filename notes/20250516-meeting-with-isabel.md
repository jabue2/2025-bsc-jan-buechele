# Personal meeting with Isabel

Time: 60 Minutes

- **LLM Performance Metrics:**
    - We talked about adding a "words generated per second" metric, which Luigj is using. This will be good for comparing LLMs and understanding why one might take longer if it's generating more content. I'll probably add this to my analysis.
- **LLM Context Experimentation:**
    - Isabel suggested we could try experimenting with different ways of phrasing the context we give to the LLM. This could help us see how it affects the LLM's answers, especially regarding child safety and any hallucinations or wrong information – some incorrect answers might be because the LLM is trying to be child-friendly.
- **LLM Answer Evaluation:**
    - For evaluating the LLM's answers, Isabel recommended we do it manually. We can set a few criteria and then go through the responses ourselves. She also suggested randomizing the responses and hiding which LLM produced them during evaluation to avoid any bias.
- **Thesis Focus:**
    - I'll probably not focus too much on the readability of the LLM responses.
    - I'll be concentrating more on analyzing the different pipelines for processing, as this is an area where my work differs from Luigj's. He has to run everything on the server, whereas I can explore other methods, which will also impact privacy and usability – something we've discussed before.
- **Literature Review Suggestions:**
    - Isabel gave us some ideas for the literature review, like looking into papers about toys, LLMs, and hallucinations.
    - She also suggested finding repositories or papers on Speech-to-Text (STT) and Text-to-Speech (TTS) models, which is helpful since Luigj and I weren't sure about this part.
- **Graphs and Data Visualization:**
    - Isabel liked the graphs and said we can keep making them in a similar way.
    - A key suggestion was to show some variance in the data, not just the average. She mentioned that with seaborn, we can easily add indicators for outliers or show the general data spread, which is a good point since we have a lot of data.