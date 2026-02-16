from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# STEP 1: Explicitly download the model to your local path
# local_model_path = "./models/phi-2"
# snapshot_download(
#     repo_id="microsoft/phi-2",
#     local_dir=local_model_path,
#     local_dir_use_symlinks=False  # This ensures actual files are copied
# )


local_model_path = "./models/tinyllama"

# Download
snapshot_download(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    local_dir=local_model_path,
    local_dir_use_symlinks=False
)

# STEP 2: Now load from your local path
tokenizer = AutoTokenizer.from_pretrained(local_model_path)
model = AutoModelForCausalLM.from_pretrained(local_model_path)