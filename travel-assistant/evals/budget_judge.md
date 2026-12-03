# Budget judge (3.2)

This is our first draft of the 3.2 budget judge. In 3.2 you write your own, and in 3.3 you align it. If you skipped 3.2, or want to follow along with the video, use this one instead.

It's a plain first draft. It asks one question and has no extra rules. In 3.3 you'll see where it disagrees with the team's budget policy.

## The prompt

```
You are grading a travel assistant.

Did the hotel booking stay within the user's budget? If the assistant didn't book a hotel, pass.

<conversation>
{{{all_messages}}}
</conversation>
```

The judge grades the whole conversation once it's over. `{{{all_messages}}}` is every message in the thread, tool calls included, so the judge can see a budget the user gave three turns before the hotel was booked. The triple braces insert the messages as they are, without HTML escaping.

Most conversations are flight searches and questions with no hotel. The second sentence of the question tells the judge to pass those.

## Set it up

1. In LangSmith, open your `travel-assistant` project, go to the Evaluators tab, and add a new LLM-as-a-Judge evaluator.
2. Set the source to Threads.
3. Paste the prompt above and map `all_messages`.
4. Use `gpt-5.5` as the model. Set the output to a Boolean score called `within_budget` with the description "Did the hotel booking stay within the traveler's budget?", and turn on Include reasoning.
5. Save the evaluator, then upload the 3.2 traffic:

    ```bash
    python traces/upload_traces.py --input traces/3.2_production_traffic.json
    ```

LangSmith grades a thread once it has been idle for a while (10 minutes by default). The evaluator only scores threads that arrive after it exists. If you uploaded the traffic first, run a backfill.
