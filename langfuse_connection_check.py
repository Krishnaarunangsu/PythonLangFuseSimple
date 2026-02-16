import os
from dotenv import load_dotenv
from langfuse import Langfuse

# Load environment variables
load_dotenv()

# Debug: Check if variables are loaded (showing only first few chars)
pk = os.getenv('LANGFUSE_PUBLIC_KEY', 'NOT FOUND')
sk = os.getenv('LANGFUSE_SECRET_KEY', 'NOT FOUND')
host = os.getenv('LANGFUSE_BASE_URL', 'NOT FOUND')

print(f"Public Key starts with: {pk[:10]}... (length: {len(pk)})")
print(f"Secret Key starts with: {sk[:10]}... (length: {len(sk)})")
print(f"Host: {host}")

# Initialize LangFuse
langfuse = Langfuse()

# Test connection
try:
    if langfuse.auth_check():
        print("✓ Successfully connected to LangFuse Cloud!")
    else:
        print("✗ Authentication failed")
except Exception as e:
    print(f"✗ Error: {e}")