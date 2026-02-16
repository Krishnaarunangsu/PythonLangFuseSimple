import langfuse
import langchain
import transformers
import torch

# LangFuse doesn't have a __version__ attribute
print(f"LangFuse package location: {langfuse.__file__}")

# These packages do have version attributes
print(f"LangChain version: {langchain.__version__}")
print(f"Transformers version: {transformers.__version__}")
print(f"PyTorch version: {torch.__version__}")

# Check if we can import the CallbackHandler correctly
try:
    from langfuse.langchain import CallbackHandler
    print("✓ LangFuse CallbackHandler imported successfully")
except ImportError as e:
    print(f"✗ Failed to import CallbackHandler: {e}")

# Check LangFuse client
try:
    from langfuse import Langfuse
    client = Langfuse()
    print("✓ LangFuse client initialized successfully")
    print(f"LangFuse client info: {client}")
except Exception as e:
    print(f"✗ Failed to initialize LangFuse client: {e}")