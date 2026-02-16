import os
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file
load_dotenv()

# The CallbackHandler will automatically use the environment variables
langfuse_handler = CallbackHandler()

# Optional: Verify connection
from langfuse import Langfuse
langfuse = Langfuse()
if langfuse.auth_check():
    print("✓ Successfully connected to LangFuse Cloud!")
else:
    print("✗ Connection failed. Check your credentials.")