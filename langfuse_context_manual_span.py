import os
from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import time

load_dotenv()

# Initialize LangFuse
from langfuse import Langfuse

langfuse = Langfuse()
langfuse_handler = CallbackHandler()

# Load model (same as before)
local_model_path = "./models/phi-2"
tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    device_map="auto",
    torch_dtype="auto",
    trust_remote_code=True
)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=100)
local_llm = HuggingFacePipeline(pipeline=pipe)


# --- TRACING WITH CONTEXT MANAGERS ---
def process_user_request(user_input: str, session_id: str):
    """
    Process a user request with detailed manual tracing.
    """

    # Start a trace for this entire request
    with langfuse.trace(
            name="user-request",
            session_id=session_id,
            user_id="user-123",  # Optional: track which user made the request
            metadata={
                "environment": "development",
                "user_input": user_input
            }
    ) as trace:
        # Span 1: Input validation
        with trace.span(name="validate-input") as span:
            time.sleep(0.1)  # Simulate validation
            is_valid = len(user_input) > 3
            span.update(
                input={"user_input": user_input},
                output={"is_valid": is_valid}
            )
            if not is_valid:
                span.update(metadata={"error": "Input too short"})
                return {"error": "Input too short"}

        # Span 2: Generate response (with nested generation)
        with trace.span(name="generate-response") as span:
            # Nested generation for the LLM call
            with trace.generation(
                    name="llm-call",
                    model="phi-2",
                    model_parameters={
                        "temperature": 0.7,
                        "max_new_tokens": 100
                    }
            ) as generation:
                # Create and run chain
                prompt = PromptTemplate.from_template(
                    "Answer this question briefly: {question}"
                )
                chain = prompt | local_llm | StrOutputParser()

                start_time = time.time()
                response = chain.invoke(
                    {"question": user_input},
                    config={"callbacks": [langfuse_handler]}
                )
                end_time = time.time()

                # Update generation with usage info
                generation.update(
                    input=user_input,
                    output=response,
                    usage_details={
                        "latency_ms": (end_time - start_time) * 1000
                        # Note: Token counts would need custom implementation
                    }
                )

            # Span 3: Post-process response
            with trace.span(name="post-process") as post_span:
                time.sleep(0.05)  # Simulate post-processing
                processed_response = response.strip()
                post_span.update(output={"processed": True})

            span.update(output={"final_response": processed_response})

        # Add the final output to the trace
        trace.update(output={"result": processed_response})

        return processed_response


# Run with manual tracing
if __name__ == "__main__":
    result = process_user_request(
        "What is machine learning?",
        session_id=f"session-{int(time.time())}"
    )
    print(f"Response: {result}")

    # Flush events
    langfuse.flush()
    print("✅ Traces sent to LangFuse Cloud!")