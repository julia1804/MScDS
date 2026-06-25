# https://github.com/huggingface/transformers
# https://huggingface.co/google/gemma-3-1b-it
# https://mlco2.github.io/codecarbon/examples.html
# https://huggingface.co/datasets/fka/prompts.chat

from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import json

prompts = pd.read_csv("promptsCleaned.csv")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")
config = AutoConfig.from_pretrained("google/gemma-3-1b-it")

model = AutoModelForCausalLM.from_config(config)
print(json.dumps(config.to_dict(), indent=2))

print(model.eval() )

messages = [
    {"role": "system", "content": "You give clear answers with an explanation."},
    {"role": "user", "content": prompts['prompt'].iloc[4]}
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=1)
tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])

def get_layer_info(model):
    """Extract detailed information about each model layer."""
    layer_info = []
    
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            num_params = sum(p.numel() for p in module.parameters())
            layer_info.append({
                'layer_name': name,
                'layer_type': type(module).__name__,
                'parameters': num_params,
                'trainable': any(p.requires_grad for p in module.parameters())
            })
    
    return layer_info

# Get detailed layer information
layers = get_layer_info(model)
for layer in layers:
    print(f"{layer['layer_name']}: {layer['layer_type']} "
          f"({layer['parameters']:,} parameters)")