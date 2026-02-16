import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Check if API keys are set
print("Checking environment variables...")
print(f"LANGFUSE_PUBLIC_KEY: {'✓ Set' if os.getenv('LANGFUSE_PUBLIC_KEY') else '✗ Not set'}")
print(f"LANGFUSE_SECRET_KEY: {'✓ Set' if os.getenv('LANGFUSE_SECRET_KEY') else '✗ Not set'}")

try:
    # Import LangFuse components
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    print("\n✓ LangFuse imports successful")

    # Initialize LangFuse client
    client = Langfuse()
    print("✓ LangFuse client initialized")

    # Initialize callback handler
    handler = CallbackHandler()
    print("✓ CallbackHandler initialized")

    print("\n✅ All LangFuse components are working correctly!")

except Exception as e:
    print(f"\n❌ Error: {e}")