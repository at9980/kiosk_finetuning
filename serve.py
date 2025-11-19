import uvicorn
from fastapi import FastAPI
from langchain_core.runnables import RunnableLambda
from langserve import add_routes
from pydantic import BaseModel, Field
from inference import load_vllm_model, generate_response_vllm

# Initialize vLLM model globally
print("Initializing vLLM model...")
llm = load_vllm_model()
if llm is None:
    raise RuntimeError("Failed to initialize vLLM model")

class Input(BaseModel):
    input: str = Field(..., description="User input text for the McDonald's cart builder")

class Output(BaseModel):
    output: str = Field(..., description="Generated cart summary")

def inference_func(inputs: dict) -> str:
    """
    Wrapper function for inference.
    Expects input dict with key 'input'.
    """
    user_input = inputs.get("input")
    if not user_input:
        raise ValueError("Input must contain 'input' key")
    
    try:
        response = generate_response_vllm(llm, user_input)
        return response
    except Exception as e:
        return f"Error during inference: {str(e)}"

# Create Runnable
runnable = RunnableLambda(inference_func).with_types(input_type=Input, output_type=str)

# Create FastAPI app
app = FastAPI(
    title="Qwen McDonald's Cart Builder API",
    version="1.0",
    description="API for Qwen fine-tuned model using LangServe",
)

# Add routes
add_routes(
    app,
    runnable,
    path="/qwen",
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
