from openai import OpenAI
import json
import os
from datetime import datetime

def refine_to_prism(user_prompt: str) -> tuple[str, dict]:
    """
    Refines a regular user prompt into PRISM Kernel format.
    
    PRISM Framework Components:
    - Purpose: Clear objective and rationale
    - Role: Context for AI's perspective
    - Input: Layered inputs (core details, optional context, constraints)
    - Structure: Modular output format
    - Monitor: Verification methods
    
    Args:
        user_prompt: Original user prompt with instructions and context
        
    Returns:
        Tuple of (PRISM-formatted prompt string, full response dict)
    """
    
    # System prompt to guide the model in reformatting
    system_instruction = """You are a prompt engineering expert specializing in the PRISM Kernel method.

Your task is to transform user prompts into well-structured PRISM format with these components:

1. **Purpose**: Define the clear objective and business rationale
2. **Role**: Assign an appropriate role/perspective for the AI
3. **Input**: Break down into:
   - Core Details: Essential information
   - Optional Context: Additional background
   - Constraints: Boundaries and limitations
4. **Structure**: Define modular output sections and format
5. **Monitor**: Specify verification methods and success criteria

Transform the following prompt into PRISM format. Output ONLY the reformatted PRISM prompt, clearly labeled with each section."""

    # Connect to LMStudio via OpenAI-compatible API
    try:
        # Initialize OpenAI client with LM Studio base URL
        client = OpenAI(
            base_url="http://localhost:1234/v1",
            api_key="not-needed"  # LM Studio doesn't require an API key
        )
        
        print("[Debug] Client initialized, sending chat completion request...")  # Debug
        
        # Create the chat completion request
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",  # Use the actual model from LM Studio
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"Original Prompt:\n{user_prompt}\n\nPRISM-Formatted Prompt:"}
            ],
            temperature=0.6,
            reasoning_effort='high',
            max_tokens=10000
        )
        
        print("[Debug] Response received, processing...")  # Debug
        
        # Convert response to dict for JSON serialization
        response_dict = response.model_dump()
        content = response.choices[0].message.content if response.choices[0].message.content else ""
        
        return content, response_dict
        
    except Exception as e:
        error_msg = f"Error: {str(e)}\nMake sure LM Studio is running on port 1234 with a model loaded."
        return error_msg, {"error": str(e)}


def save_outputs(user_prompt: str, prism_prompt: str, response_data: dict):
    """Save the outputs to JSON and text files in the outputs directory."""
    
    # Create outputs directory if it doesn't exist
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate timestamp for unique filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save JSON output
    json_filename = os.path.join(output_dir, f"prism_output_{timestamp}.json")
    json_data = {
        "timestamp": datetime.now().isoformat(),
        "original_prompt": user_prompt,
        "prism_formatted_prompt": prism_prompt,
        "full_response": response_data
    }
    
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    # Save text output
    text_filename = os.path.join(output_dir, f"prism_output_{timestamp}.txt")
    with open(text_filename, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("ORIGINAL PROMPT\n")
        f.write("=" * 60 + "\n\n")
        f.write(user_prompt + "\n\n")
        f.write("=" * 60 + "\n")
        f.write("PRISM-FORMATTED PROMPT\n")
        f.write("=" * 60 + "\n\n")
        f.write(prism_prompt + "\n")
    
    print(f"\n✓ Saved JSON output to: {json_filename}")
    print(f"✓ Saved text output to: {text_filename}")


def main():
    """Main function to demonstrate the prompt refiner."""
    
    print("=" * 60)
    print("PRISM Kernel Prompt Refiner")
    print("=" * 60)
    print("\nEnter your prompt (type 'END' on a new line to finish):\n")
    
    # Multi-line input
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    
    user_prompt = "\n".join(lines)
    print(f"\n[Debug] Captured prompt: {user_prompt[:100]}...")  # Debug output
    
    if not user_prompt.strip():
        print("Error: Empty prompt provided.")
        return
    
    print("\n" + "=" * 60)
    print("Refining prompt to PRISM format...")
    print("Connecting to LM Studio at http://localhost:1234/v1...")
    print("=" * 60 + "\n")
    
    # Refine the prompt
    print("[Debug] Sending request to LM Studio...")  # Debug output
    prism_prompt, response_data = refine_to_prism(user_prompt)
    print("[Debug] Received response from LM Studio")  # Debug output
    
    # Display result
    print("PRISM-Formatted Prompt:\n")
    print(prism_prompt)
    print("\n" + "=" * 60)
    
    # Save outputs to files
    save_outputs(user_prompt, prism_prompt, response_data)


if __name__ == "__main__":
    main()
