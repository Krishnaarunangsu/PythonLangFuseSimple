import os
from langfuse.langchain import CallbackHandler


# Langfuse Configuration
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-..."
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-..."
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com" # or "https://us.cloud.langfuse.com"

# Optional: Your Hugging Face token (useful for some models/configurations)
os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_..."

# Initialize the Langfuse handler for LangChain
langfuse_handler = CallbackHandler()


