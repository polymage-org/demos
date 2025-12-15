import os
import argparse
from PIL import Image
from PIL.PngImagePlugin import PngInfo


# Main function
def main(file_path):
    image = Image.open(file_path)
    image.load()  # Ensures PNG metadata is fully loaded
    print(image.info)



# Entry point of the program
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="display the image metadata")
    parser.add_argument('file', type=str, help='file path')
    args = parser.parse_args()
    # Access the file paths from args.files
    file_path = args.file
    main(file_path)

