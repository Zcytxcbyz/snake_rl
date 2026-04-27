"""
Cleanup script: Delete all files in the checkpoints directory (keep empty directory)
Usage:
    python clean.py          # Interactive confirmation
    python clean.py --force  # Force deletion without confirmation
"""
import os
import shutil
import argparse
from config import config

def clean_checkpoints(force=False):
    save_dir = config.get('save_dir', 'checkpoints')
    if not os.path.exists(save_dir):
        print(f"Directory {save_dir} does not exist, no cleanup needed.")
        return

    files = os.listdir(save_dir)
    if not files:
        print(f"Directory {save_dir} is already empty.")
        return

    print(f"About to delete all files and subdirectories in {save_dir}:")
    for f in files:
        print(f"  {f}")

    if not force:
        confirm = input("Are you sure you want to delete? (y/N): ")
        if confirm.lower() != 'y':
            print("Operation cancelled.")
            return

    # Delete all contents (keep the directory itself)
    for filename in files:
        file_path = os.path.join(save_dir, filename)
        if os.path.isfile(file_path) or os.path.islink(file_path):
            os.unlink(file_path)
        elif os.path.isdir(file_path):
            shutil.rmtree(file_path)

    print(f"Cleanup complete, {save_dir} directory is now empty.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean up checkpoints directory")
    parser.add_argument('--force', '-f', action='store_true', help="Skip confirmation and delete directly")
    args = parser.parse_args()
    clean_checkpoints(force=args.force)
