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

    num_attention_heads = config.num_attention_heads
    num_kv_heads = getattr(config, "num_key_value_heads", num_attention_heads)
    head_dim = getattr(config, "head_dim", config.hidden_size // num_attention_heads)

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        print(f"\n========== Layer {i} ==========")
        print(f"q_proj.weight.shape: {attn.q_proj.weight.shape}")
        print(f"k_proj.weight.shape: {attn.k_proj.weight.shape}")
        print(f"v_proj.weight.shape: {attn.v_proj.weight.shape}")

        print(f"Q matrix: {config.hidden_size} -> {attn.q_proj.out_features} "
            f"= {num_attention_heads} heads x {head_dim} head_dim")
        print(f"K matrix: {config.hidden_size} -> {attn.k_proj.out_features} "
            f"= {num_kv_heads} KV heads x {head_dim} head_dim")
        print(f"V matrix: {config.hidden_size} -> {attn.v_proj.out_features} "
            f"= {num_kv_heads} KV heads x {head_dim} head_dim")
        
    # Free memory before loading next model
    del model

con.close()




