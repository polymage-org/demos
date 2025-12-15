import os
import argparse
from PIL import Image

from polymage.agent.image_captioner_agent import ImageCaptionerAgent
from polymage.platform.lmstudio import LMStudioPlatform
from polymage.media.image_media import ImageMedia
"""
Ever wanted to try to reproduce an image with a text2image AI

This simple workflow
- use an llm to analyse an image and crete a text2image prompt
"""

CAPTION_PROMPT = """
Describe the visual content of the image in detail, focusing solely on the objects, people, scenery, colors, composition, and any observable actions or interactions.
Do not mention or include any text, watermarks, signatures, logos, or other elements that may appear in the image.
FORMAT the image description as one paragraph
"""

lmstudio = LMStudioPlatform(host='127.0.0.1:1234')

captioner = ImageCaptionerAgent(platform=lmstudio, model="qwen/qwen3-vl-30b")


# Main function
def main(file_paths):
    for source_path in file_paths:
        image = Image.open(source_path)
        imagemedia = ImageMedia(image)
        image_description = captioner.run(prompt=CAPTION_PROMPT, media=[imagemedia])
        print(image_description)


# Entry point of the program
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="generate a text2image prompt from a source image")
    parser.add_argument('files', type=str, nargs='+', help='One or more file paths to process')
    args = parser.parse_args()
    # Access the file paths from args.files
    file_paths = args.files
    main(file_paths)

