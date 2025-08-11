import streamlit as st
from transformers import pipeline, AutoTokenizer

# Load tokenizer & model
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    generator = pipeline(
        "text-generation",
        model="gpt2",
        tokenizer=tokenizer,
        framework="pt"
    )
    return generator, tokenizer

generator, tokenizer = load_model()

# Streamlit UI
st.title("Paragraph Text Generator (GPT-2)")

user_input = st.text_area("Enter your paragraph here:", height=150)
max_tokens = st.slider("Max new tokens to generate:", 50, 300, 150)

if st.button("Generate"):
    if user_input.strip():
        with st.spinner("Generating text..."):
            output = generator(
                user_input,
                max_new_tokens=max_tokens,
                num_return_sequences=1,
                truncation=True,
                pad_token_id=tokenizer.eos_token_id
            )[0]['generated_text']
        st.subheader("Generated Output:")
        st.write(output)
    else:
        st.warning("Please enter a paragraph first.")

