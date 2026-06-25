# https://github.com/huggingface/transformers
# https://huggingface.co/google/gemma-3-1b-it
# https://mlco2.github.io/codecarbon/examples.html
# https://huggingface.co/datasets/fka/prompts.chat

from codecarbon import EmissionsTracker
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import sqlite3

con = sqlite3.connect("energiesActivation.db")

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
    "relu_activation": {
        "hidden_activation": "relu",
    },
    "tanh_activation": {
        "hidden_activation": "tanh",
    },
    "gelu_tanh_activation": {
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




