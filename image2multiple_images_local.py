import os
import re
import time
import argparse
from json_repair import repair_json
from PIL import Image
from pydantic import BaseModel, Field

from polymage.media.image_media import ImageMedia
from polymage.agent.instruct_agent import InstructAgent
from polymage.agent.image_captioner_agent import ImageCaptionerAgent
from polymage.agent.image_generator_agent import ImageGeneratorAgent
from polymage.platform.lmstudio import LMStudioPlatform
from polymage.platform.drawthings import DrawThingsPlatform
from polymage.platform.cloudflare import CloudflarePlatform

"""
Ever wanted to try to reproduce an image with a text2image AI

This simple workflow
- step1 : use an LLM to analyse and describe the image
- step2 : use an LLM to create a list of text2image prompts to reproduce the image
- step3 : loop on the generated prompts to create multiple images with a text2image AI (here DrawThings)
"""

#
# where to save the files
#
SAVE_IMAGE_DIR = os.path.expanduser("~/Downloads/")

#
# We use 2 plaforms, both need to be started and ready to receive requests
#
lmstudio = LMStudioPlatform(host='127.0.0.1:1234')
drawthings = DrawThingsPlatform(host='127.0.0.1:7860')

#
# captioner agent
#
CAPTION_PROMPT = """
Describe the visual content of the image in detail, focusing solely on the objects, people, scenery, colors, composition, and any observable actions or interactions.
Do not mention or include any text, watermarks, signatures, logos, or other elements that may appear in the image.
FORMAT the image description as one paragraph
"""
captioner = ImageCaptionerAgent(platform=lmstudio, model="qwen/qwen3-vl-30b")

#
# prompt creator agent
#
SYSTEM_PROMPT = """
	You are an AI prompt creator.
	From an image description create 5 unique high quality text2image prompts to reproduce the image with improved aesthetic.
	Use your knowledge of art and design to create new visually appealing image.
    Consider using visual random elements such as location, shading, perspective, composition, art and artist styles.
    Use your imagination and creativity to add any additional details that may enhance the image and make it more interesting.
	Each prompt must be unique, keep the scene layout, but use very different art genres and artist styles for each prompt.
	FORMAT the output as a list of prompts (NO extra text, NO numbers, NO markdown).
"""
#
# expected output format
#
json_schema = {
    "type": "object",
    "properties": {
        "prompts": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 5
        }
    },
    "required": ["prompts"]
}
multi_prompter = InstructAgent(platform=lmstudio, model="qwen/qwen3-vl-30b", response_model=json_schema, system_prompt=SYSTEM_PROMPT)

#
# image creatot Agent
#
illustrator = ImageGeneratorAgent(platform=drawthings, model="zimage_turbo")

#
# parse (and clean) the json_str and return a list of prompts
#
def parse_json(json_str):
    try:
        # remove any newlines from text
        clean_text = "".join(json_str.splitlines())
    	# try to fix the json
        prompt_data = repair_json(clean_text, return_objects=True)
        # the key is not always the world "prompts"
        return list(prompt_data.values())[0]
    except ValueError:
        print(f"Failed to extract data from{json_str}\n")
        return []

#
# generate a unique file name from the prompt
#
def generate_unique_path(text, max_length=240):
	# Replace non-alphanumeric characters with '_'
	cleaned = re.sub(r'[^a-zA-Z0-9]', '_', text)
	# Truncate to max_length
	truncated =  cleaned[:max_length]
    # get curent unix time
	current_unix_time_str = str(int(time.time()))
	return f"{truncated}{current_unix_time_str}"


# Main function
def main(file_paths):
    for source_path in file_paths:
        source_image = Image.open(source_path)
        imagemedia = ImageMedia(source_image)

        # step1 : call the captioner Agent get the image description
        image_description = captioner.run(prompt=CAPTION_PROMPT, media=[imagemedia])
        print(image_description)

        # step2 : call the multi_prompter Agent to get a list of text2image prompts
        response = multi_prompter.run(prompt=image_description)
        prompt_list = parse_json(response)

        # step3 : loop on the text2image prompt list
        for i, prompt in enumerate(prompt_list):
            print(f"Generating image {i + 1}: {prompt}")
            # call the illustrator agent to create an Image
            generated_image = illustrator.run(prompt=prompt)
            # generate an unique filename from the prompt
            path = f"{SAVE_IMAGE_DIR}{generate_unique_path(prompt)}.png"
            # save the image (and the metadata) to file
            generated_image.save_to_file(path)


# Entry point of the program
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="generate images with an LLM and Drawthings from one or more source images")
    parser.add_argument('files', type=str, nargs='+', help='One or more file paths to process')
    args = parser.parse_args()
    # Access the file paths from args.files
    file_paths = args.files
    main(file_paths)


