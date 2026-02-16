import os
from dotenv import load_dotenv
from langfuse import observe, get_client
from langfuse.langchain import CallbackHandler
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize LangFuse
from langfuse import Langfuse

langfuse = Langfuse()

# Verify connection
if langfuse.auth_check():
    print("✓ Connected to LangFuse Cloud")

# Initialize callback handler for LangChain
langfuse_handler = CallbackHandler()

# Load your local model
local_model_path = "./models/phi-2"
tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    device_map="auto",
    torch_dtype="auto",
    trust_remote_code=True
)

# Create pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100,
    temperature=0.7
)

# Wrap for LangChain
local_llm = HuggingFacePipeline(pipeline=pipe)


# --- TRACING WITH @observe DECORATOR ---
@observe(name="poem-generator")  # This automatically traces the function
def generate_poem(topic: str) -> str:
    """
    Generate a poem about a given topic.
    This entire function is traced by LangFuse.
    """
    # Create prompt
    prompt = PromptTemplate.from_template("Write a short poem about {topic}.")
    chain = prompt | local_llm | StrOutputParser()

    # Invoke with LangFuse callback
    response = chain.invoke(
        {"topic": topic},
        config={"callbacks": [langfuse_handler]}
    )

    return response


@observe(name="story-generator")
def generate_story(topic: str, style: str = "fantasy") -> str:
    """Generate a short story with tracing."""
    prompt = PromptTemplate.from_template(
        "Write a short {style} story about {topic} in 3 sentences."
    )
    chain = prompt | local_llm | StrOutputParser()

    response = chain.invoke(
        {"topic": topic, "style": style},
        config={"callbacks": [langfuse_handler]}
    )

    return response


@observe(name="main-workflow")  # Trace the entire workflow
def main_workflow():
    """Main workflow that calls multiple traced functions."""

    # These calls will appear as nested spans under main-workflow
    poem = generate_poem("artificial intelligence")
    print(f"Poem:\n{poem}\n")

    story = generate_story("a robot learning to paint", "sci-fi")
    print(f"Story:\n{story}\n")

    return {"poem": poem, "story": story}


# Run the traced workflow
if __name__ == "__main__":
    result = main_workflow()

    # Flush events in short-lived applications [citation:2]
    langfuse.flush()
    print("✅ Traces sent to LangFuse Cloud!")