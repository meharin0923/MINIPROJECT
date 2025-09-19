import os
import shutil
from pathlib import Path

def create_directory(directory):
    """Create a directory if it doesn't exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

def get_image_paths(directory):
    """Get all image file paths from a directory."""
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    return [str(p) for p in Path(directory).glob('*') if p.suffix.lower() in image_extensions]

def copy_files(file_paths, destination):
    """Copy files to destination directory."""
    create_directory(destination)
    for file_path in file_paths:
        shutil.copy2(file_path, destination)
        print(f"Copied: {file_path} -> {destination}")

def get_class_distribution(data_dir):
    """Get the distribution of classes in the dataset."""
    class_counts = {}
    for class_dir in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_dir)
        if os.path.isdir(class_path):
            class_counts[class_dir] = len(get_image_paths(class_path))
    return class_counts

def print_dataset_info(data_dir):
    """Print information about the dataset."""
    print("\n=== Dataset Information ===")
    for split in ['train', 'test']:
        split_dir = os.path.join(data_dir, split)
        if os.path.exists(split_dir):
            print(f"\n{split.capitalize()} Set:")
            class_dist = get_class_distribution(split_dir)
            for class_name, count in class_dist.items():
                print(f"  {class_name}: {count} images") 