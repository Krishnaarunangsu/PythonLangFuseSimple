import os
import time
from dotenv import load_dotenv
from langfuse import observe, get_client, Langfuse
from langfuse.langchain import CallbackHandler
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


class TracedLLMApplication:
    def __init__(self, model_path: str = "./models/phi-2"):
        """Initialize the application with tracing."""

        # Initialize LangFuse
        self.langfuse = Langfuse()
        if not self.langfuse.auth_check():
            raise Exception("Failed to connect to LangFuse")

        self.handler = CallbackHandler()
        self.model_path = model_path
        self._load_model()

    def _load_model(self):
        """Load the local model."""
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True
        )
        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=100,
            temperature=0.7
        )
        self.llm = HuggingFacePipeline(pipeline=pipe)

    @observe(name="generate-content")
    def generate_content(self, topic: str, content_type: str = "poem") -> str:
        """
        Generate content with full tracing.

        CORRECT WAY: Use get_client() and update_current_trace/span
        """
        # Get the Langfuse client and update the current trace/span
        langfuse = get_client()

        # Update the current trace with metadata
        langfuse.update_current_trace(
            metadata={
                "content_type": content_type,
                "topic": topic,
                "timestamp": time.time()
            },
            tags=[content_type, "production"]
        )

        # Update the current span with processing info
        langfuse.update_current_span(
            metadata={"stage": "generation_started"}
        )

        # Select template based on content type
        templates = {
            "poem": "Write a short poem about {topic}.",
            "story": "Write a 2-sentence story about {topic}.",
            "explanation": "Explain {topic} in simple terms."
        }

        template = templates.get(content_type, templates["poem"])
        prompt = PromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()

        # Invoke with callback
        response = chain.invoke(
            {"topic": topic},
            config={"callbacks": [self.handler]}
        )

        # Update the current span with the response
        langfuse.update_current_span(
            output={"response_length": len(response)},
            metadata={"stage": "generation_completed"}
        )

        return response

    @observe(name="process-request")
    def process_request(self, query: str, content_type: str = "poem", session_id: str = None):
        """Process a user request with nested tracing."""

        langfuse = get_client()

        # Update trace with request info
        langfuse.update_current_trace(
            session_id=session_id or f"session-{int(time.time())}",
            user_id="user-123",
            input={"query": query, "type": content_type}
        )

        # Generate content (this will be a child span automatically)
        response = self.generate_content(query, content_type)

        # Add a score to the trace
        langfuse.get_current_trace().score(
            name="response_quality",
            value=0.95 if len(response) > 50 else 0.7,
            comment=f"Response length: {len(response)} chars"
        )

        # Update trace with output
        langfuse.update_current_trace(
            output={"response": response}
        )

        return response

    def run(self):
        """Run the application."""

        # Process multiple requests
        requests = [
            ("machine learning", "explanation", "session-1"),
            ("ocean", "poem", "session-1"),
            ("AI", "story", "session-2")
        ]

        for query, content_type, session_id in requests:
            print(f"\nProcessing: {query}")
            result = self.process_request(query, content_type, session_id)
            print(f"Result: {result[:100]}...")
            time.sleep(1)

        # Flush all traces
        self.langfuse.flush()
        print("\n✅ All traces sent to LangFuse Cloud!")


# Run the application
if __name__ == "__main__":
    app = TracedLLMApplication()
    app.run()