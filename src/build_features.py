"""Compatibility CLI: use the single versioned extraction implementation."""
import argparse
from src.batch_features import build_dataset

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--method', choices=['none', 'gray_world'], default='none')
    args = parser.parse_args()
    build_dataset(args.image_dir, args.output_dir, args.method)
