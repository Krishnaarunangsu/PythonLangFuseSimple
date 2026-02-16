import os
from huggingface_hub import snapshot_download
from langfuse.langchain import CallbackHandler
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# Setup LangFuse
langfuse_handler = CallbackHandler()

# Define your local path
local_model_path = "./models/phi-2"

# DOWNLOAD the model first (only needed once)
print(f"Downloading model to {local_model_path}...")
os.makedirs(local_model_path, exist_ok=True)
snapshot_download(
    repo_id="microsoft/phi-2",
    local_dir=local_model_path,
    local_dir_use_symlinks=False,
    ignore_patterns=["*.safetensors"]  # Optional: skip large files if needed
)

# NOW load from your local path
print("Loading model from local disk...")
tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    device_map="auto",
    torch_dtype="auto",
    trust_remote_code=True
)

# Create pipeline and continue with your LangFuse setup...
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=100)
local_llm = HuggingFacePipeline(pipeline=pipe)

# Rest of your code...