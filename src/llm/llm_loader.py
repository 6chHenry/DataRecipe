from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model_and_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        
    )
    print(f"DEBUG: {model_name} loaded successfully.")

    return model, tokenizer
