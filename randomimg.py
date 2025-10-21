import os
import random
import shutil
import re

# Source and destination folders
source_folder = '/Users/jinayshah/Desktop/Boxes/Animal-Frames/animal'
destination_folder = '/Users/jinayshah/Desktop/Boxes/Final_animal_img'

# Ensure the destination folder exists
os.makedirs(destination_folder, exist_ok=True)

# Get all image files from the source folder
all_images = [f for f in os.listdir(source_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]

# Sort images based on their numeric index
def get_image_index(filename):
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else -1

all_images.sort(key=get_image_index)

# Exclude the first 1230 images
images_to_select_from = all_images[1230:]

# Check if we have enough images to select from
if len(images_to_select_from) < 1500:
    print(f"Error: Not enough images to select from. Only {len(images_to_select_from)} images available after excluding the first 1230.")
else:
    # Randomly select 1500 images
    selected_images = random.sample(images_to_select_from, 1500)

    # Copy selected images to the destination folder
    for image in selected_images:
        source_path = os.path.join(source_folder, image)
        destination_path = os.path.join(destination_folder, image)
        shutil.copy2(source_path, destination_path)

    print(f"Successfully copied 1500 randomly selected images to {destination_folder}")