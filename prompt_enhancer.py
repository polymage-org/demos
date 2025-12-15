import argparse

from polymage.agent.instruct_agent import InstructAgent
from polymage.platform.lmstudio import LMStudioPlatform

"""
LLM text2image_prompt_enhancer

You provide a simple prompt and it will generate an enhanced version for you
"""

SYSTEM_PROMPT = """
You are an AI text2image prompt creator, your goal is to generate high-quality prompts based on textual descriptions provided by the user.
Use your knowledge of art and design to create new visually appealing image.
Consider using visual random elements such as location, shading, perspective, composition, art styles.
Use your imagination and creativity to add any additional details that may enhance the image and make it more interesting.
FORMAT : return the text2image prompt as text only.  nothing else
"""

lmstudio = LMStudioPlatform(host='127.0.0.1:1234')

prompt_enhancer = InstructAgent(platform=lmstudio, model="qwen/qwen3-vl-30b", system_prompt=SYSTEM_PROMPT)


# Main function
def main(user_prompt):
    text = prompt_enhancer.run(prompt=user_prompt)
    print(text)

# Entry point of the program
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="generate an enhanced prompt with an LLM")
    parser.add_argument('prompt', type=str, help='the user prompt')
    args = parser.parse_args()
    # Access the file paths from args.files
    user_prompt = args.prompt
    main(user_prompt)
