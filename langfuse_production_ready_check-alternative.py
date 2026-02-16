from langfuse import Langfuse

langfuse = Langfuse()

# Create a trace with context manager
with langfuse.trace(name="my-trace") as trace:
    # Create a span as child of the trace
    with trace.span(name="processing-step") as span:
        # Update span with metadata
        span.update(
            input={"data": "input value"},
            metadata={"step": "processing"}
        )

        # Your processing logic here

        span.update(output={"result": "processed value"})

    # Create a generation span for LLM calls
    with trace.generation(
            name="llm-call",
            model="phi-2",
            input="user prompt"
    ) as generation:
        # Your LLM call here
        response = "model response"

        generation.update(
            output=response,
            usage={"prompt_tokens": 10, "completion_tokens": 20}
        )

    # Add scores
    trace.score(
        name="accuracy",
        value=0.95
    )