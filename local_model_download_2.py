# from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
# This will download to cache directory (~/.cache/huggingface/hub/)
# NOT to your specified ./models/phi-2 path
model = AutoModelForCausalLM.from_pretrained("microsoft/phi-2")
tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")

# To save a copy to your desired location:
model.save_pretrained("./models/phi-2")
tokenizer.save_pretrained("./models/phi-2")