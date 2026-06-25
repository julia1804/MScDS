# https://github.com/huggingface/transformers
# https://huggingface.co/google/gemma-3-1b-it
# https://mlco2.github.io/codecarbon/examples.html
# https://huggingface.co/datasets/fka/prompts.chat

from codecarbon import EmissionsTracker
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import sqlite3

con = sqlite3.connect("energiesParameter.db")

con.execute("""
    CREATE TABLE IF NOT EXISTS emissions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        config TEXT NOT NULL,
        iteration INTEGER NOT NULL,
        kwh_per_iteration REAL NOT NULL,
        UNIQUE(config, iteration)
    )
""")
con.commit()


prompts = pd.read_csv("promptsCleaned.csv")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")

configurations = {
    "1_attentionHead": {
        "num_attention_heads": 1,
    },
    "2_attentionHeads": {
        "num_attention_heads": 2,
    },
    "4_attentionHeads": {
        "num_attention_heads": 4,
    },
    "6_attentionHeads": {
        "num_attention_heads": 6,
    },
    "8_attentionHeads": {
        "num_attention_heads": 8,
    },
    "10_attentionHeads": {
        "num_attention_heads": 10,
    },
    "12_attentionHeads": {
        "num_attention_heads": 12,
    },
    "14_attentionHeads": {
        "num_attention_heads": 14,
    },
    "16_attentionHeads": {
        "num_attention_heads": 16,
    },
    "18_attentionHeads": {
        "num_attention_heads": 18,
    },
    "relu_activation": {
        "hidden_activation": "relu",
    },
    "tanh_activation": {
        "hidden_activation": "tanh",
    },
    "gelu_tanh_activation": {
    },
    "2_layers": {
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention"] * 2,
    },
    "8_layers": {
        "num_hidden_layers": 8,
        "layer_types": ["sliding_attention"]*5+["full_attention"]+["sliding_attention"]*2,
    },
    "14_layers": {
        "num_hidden_layers": 14,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]*2+["sliding_attention"]*2,
    },
    "20_layers": {
        "num_hidden_layers": 20,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]*3+["sliding_attention"]*2,
    },
    "26_layers": {
        "num_hidden_layers": 26,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]*4+["sliding_attention"]*2,
    },
    "32_layers": {
        "num_hidden_layers": 32,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]*5+["sliding_attention"]*2,
    },
    "38_layers": {
        "num_hidden_layers": 38,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]*6+["sliding_attention"]*2,
    },
    "44_layers": {
        "num_hidden_layers": 44,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]*7+["sliding_attention"]*2,
    },
    "50_layers": {
	"num_hidden_layers": 50,
	"layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]*8+["sliding_attention"]*2,
    },
}

iterations = 250

for config_name, overrides in configurations.items():
    print(f"Running config: {config_name}")
    config = AutoConfig.from_pretrained("google/gemma-3-1b-it")
    print(config.layer_types)

    for key, value in overrides.items():
        setattr(config, key, value)

    model = AutoModelForCausalLM.from_config(config)
    # print(json.dumps(config.to_dict(), indent=2))


    for i in range(iterations):
        tracker = EmissionsTracker(save_to_file=False)
        tracker.start()

        messages = [
            {"role": "system", "content": "You give clear answers with an explanation."},
            {"role": "user", "content": prompts['prompt'].iloc[i]}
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

        tracker.stop()

        con.execute(
            "INSERT OR IGNORE INTO emissions (config, iteration, kwh_per_iteration) VALUES (?, ?, ?)",
            (config_name, i, tracker.final_emissions_data.energy_consumed)
        )
        con.commit()
        print(f"  Saved iteration {i} for config '{config_name}'")

    # Free memory before loading next model
    del model

con.close()




