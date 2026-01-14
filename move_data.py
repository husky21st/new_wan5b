import os
import json
import random
import shutil

# Paths
SRC_BASE = "/home/user/data/phyworld/new10003/train_000"
DST_BASE = "/home/user/data/phyworld/new10003/test_000"

SRC_VIDEO_DIR = os.path.join(SRC_BASE, "videos")
SRC_IMAGE_DIR = os.path.join(SRC_BASE, "images")
SRC_METADATA  = os.path.join(SRC_VIDEO_DIR, "metadata.jsonl")

DST_VIDEO_DIR = os.path.join(DST_BASE, "videos")
DST_IMAGE_DIR = os.path.join(DST_BASE, "images")
DST_METADATA  = os.path.join(DST_VIDEO_DIR, "metadata.jsonl")

MOVE_COUNT = 90

def load_jsonl(path):
    data = []
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    return data

def save_jsonl(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')

def main():
    # 1. Load Metadata
    print(f"Loading metadata from {SRC_METADATA}")
    src_data = load_jsonl(SRC_METADATA)
    print(f"Found {len(src_data)} items in source.")

    if len(src_data) < MOVE_COUNT:
        print(f"Error: Not enough items in source to move {MOVE_COUNT} items.")
        return

    # 2. Random Sampling
    random.seed(42) # For reproducibility
    move_items = random.sample(src_data, MOVE_COUNT)
    
    # Create a set of IDs or file_names for easy filtering
    move_filenames = set(item['file_name'] for item in move_items)
    
    # Separate remaining items
    remain_data = [item for item in src_data if item['file_name'] not in move_filenames]

    print(f"Moving {len(move_items)} items. {len(remain_data)} items will remain.")

    # 3. Move Files
    success_count = 0
    for item in move_items:
        file_name = item['file_name']
        stem = os.path.splitext(file_name)[0]
        image_name = stem + ".png"

        # Video path
        src_video_path = os.path.join(SRC_VIDEO_DIR, file_name)
        dst_video_path = os.path.join(DST_VIDEO_DIR, file_name)
        
        # Image path
        src_image_path = os.path.join(SRC_IMAGE_DIR, image_name)
        dst_image_path = os.path.join(DST_IMAGE_DIR, image_name)

        # Execute Move
        try:
            # Move Video
            if os.path.exists(src_video_path):
                shutil.move(src_video_path, dst_video_path)
            else:
                print(f"Warning: Video not found {src_video_path}")

            # Move Image
            if os.path.exists(src_image_path):
                shutil.move(src_image_path, dst_image_path)
            else:
                print(f"Warning: Image not found {src_image_path}")
            
            success_count += 1
            
        except Exception as e:
            print(f"Error moving {file_name}: {e}")

    print(f"Moved files for {success_count} items.")

    # 4. Update Metadata
    # Update Source Metadata
    print(f"Updating {SRC_METADATA} with {len(remain_data)} items.")
    save_jsonl(SRC_METADATA, remain_data)

    # Update Destination Metadata
    print(f"Loading destination metadata from {DST_METADATA}")
    dst_data = load_jsonl(DST_METADATA)
    print(f"Existing items in destination: {len(dst_data)}")
    
    dst_data.extend(move_items)
    print(f"Updating {DST_METADATA} with total {len(dst_data)} items.")
    save_jsonl(DST_METADATA, dst_data)

    print("Migration completed.")

if __name__ == "__main__":
    main()
