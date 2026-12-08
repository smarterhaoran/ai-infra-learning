from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-0.6B",
    trust_remote_code=False,
)

messages = [
    {
        "role": "system",
        "content": "You are an SRE assistant."
    },
    {
        "role": "user",
        "content": "Explain Kubernetes."
    }
]

rendered = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

raw_ids = tokenizer.encode(
    rendered,
    add_special_tokens=False,
)

content_count = sum(
    len(tokenizer.encode(
        m["content"],
        add_special_tokens=False,
    ))
    for m in messages
)

print("Rendered prompt:")
print(repr(rendered))

print("Message content tokens:", content_count)
print("Formatted prompt tokens:", len(raw_ids))
print("Difference:", len(raw_ids) - content_count)
