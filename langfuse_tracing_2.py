import os
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler
from langfuse import Langfuse
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from huggingface_hub import snapshot_download

# Load environment variables
load_dotenv()

# Verify environment variables are loaded
required_vars = ['LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY', 'LANGFUSE_BASE_URL']
missing_vars = [var for var in required_vars if not os.getenv(var)]

if missing_vars:
    print(f"❌ Missing environment variables: {', '.join(missing_vars)}")
    print("Please check your .env file")
    exit(1)

print("✓ Environment variables loaded")

# Initialize LangFuse with explicit error handling
try:
    langfuse = Langfuse()

    # Test connection
    if langfuse.auth_check():
        print("✓ Successfully connected to LangFuse Cloud!")
        print(f"  Host: {os.getenv('LANGFUSE_BASE_URL')}")
    else:
        print("✗ Authentication failed - check your API keys")
        exit(1)

except Exception as e:
    print(f"✗ Connection failed: {e}")
    exit(1)

# Initialize LangFuse callback handler
langfuse_handler = CallbackHandler()

# Download and load local model
local_model_path = "./models/phi-2"

# Download model if not exists
if not os.path.exists(local_model_path):
    print(f"\nDownloading model to {local_model_path}...")
    os.makedirs(local_model_path, exist_ok=True)
    snapshot_download(
        repo_id="microsoft/phi-2",
        local_dir=local_model_path,
        local_dir_use_symlinks=False
    )

# Load model
print("Loading model from local disk...")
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

# Create chain
prompt = PromptTemplate.from_template("Write a short poem about {topic}.")
chain = prompt | local_llm | StrOutputParser()

# Run with LangFuse tracing
print("\nGenerating response with LangFuse tracing...")
try:
    response = chain.invoke(
        {"topic": "artificial intelligence"},
        config={"callbacks": [langfuse_handler]}
    )
    print(f"\nModel Response: {response}")
    print("\n✅ Trace sent to LangFuse Cloud!")
    print("   Check your project at: https://cloud.langfuse.com")
except Exception as e:
    print(f"✗ Error during generation: {e}")