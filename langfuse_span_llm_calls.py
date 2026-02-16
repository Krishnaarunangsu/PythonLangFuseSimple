import os
from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler
import time

load_dotenv()
langfuse = get_client()
langfuse_handler = CallbackHandler()


# --- LLM-SPECIFIC TRACING WITH GENERATIONS ---
def trace_llm_interaction(prompt: str, model_name: str = "phi-2"):
    """
    Trace an LLM interaction with detailed generation information.
    """

    # Create a trace
    trace = langfuse.trace(
        name="llm-interaction",
        metadata={"prompt_template": "general-qa"}
    )

    # Create a generation span specifically for LLM calls
    generation = trace.generation(
        name="llm-response",
        model=model_name,
        model_parameters={
            "temperature": 0.7,
            "max_tokens": 150,
            "top_p": 0.95
        },
        input=prompt
    )

    try:
        # Simulate LLM call (replace with your actual model)
        start_time = time.time()

        # Your actual model call here
        from transformers import pipeline
        pipe = pipeline("text-generation", model=f"./models/{model_name}")
        response = pipe(prompt, max_new_tokens=100)[0]['generated_text']

        end_time = time.time()

        # Update generation with output and usage
        generation.update(
            output=response,
            usage_details={
                "latency_ms": (end_time - start_time) * 1000
                # Add token counts if you can get them
                # "input_tokens": input_tokens,
                # "output_tokens": output_tokens
            },
            metadata={
                "finish_reason": "stop",
                "model_version": "2.0"
            }
        )

        # End the generation
        generation.end()

        return response

    except Exception as e:
        # Handle errors in the trace
        generation.update(
            metadata={"error": str(e)},
            level="ERROR",
            status_message="LLM call failed"
        )
        generation.end()
        raise

    finally:
        # End the trace
        trace.update(output=response if 'response' in locals() else None)
        trace.end()


# Run the traced LLM interaction
if __name__ == "__main__":
    result = trace_llm_interaction("Explain neural networks in one sentence.")
    print(f"Response: {result}")
    langfuse.flush()