from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import json

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading FREE Local VLM: Qwen2.5-0.5B-Instruct ...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)


def generate_explanation(pred, confidence, caption, clip_scores):

    prompt = f"""
You are a medical assistant.
Do NOT repeat the prompt or any input text.
Only provide the explanation.

Information:
Prediction: {pred}
Confidence: {confidence}
Caption: {caption}
CLIP: {json.dumps(clip_scores)}

Write:
- Why this disease is likely
- What features support it
- How reliable the prediction is
- When to consult a dermatologist

Start directly with the explanation.
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    output = model.generate(
        inputs.input_ids,
        max_new_tokens=200,
        temperature=0.5,
        do_sample=True
    )

    full_output = tokenizer.decode(output[0], skip_special_tokens=True)

    # ⚠ Remove everything BEFORE the prompt ends (to stop echoing)
    # Find the first place model starts generating new text
    if prompt in full_output:
        explanation = full_output.replace(prompt, "").strip()
    else:
        # fallback: cut the first N characters equal to input length
        explanation = full_output[len(prompt):].strip()

    return explanation
