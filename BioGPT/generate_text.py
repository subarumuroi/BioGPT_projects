from transformers import BioGptForCausalLM, BioGptTokenizer
import torch

tokenizer = BioGptTokenizer.from_pretrained("microsoft/biogpt")
model = BioGptForCausalLM.from_pretrained("microsoft/biogpt")

prompt = "The SARS-CoV-2 virus causes"
inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(**inputs, max_length=64, num_beams=5, early_stopping=True)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))

