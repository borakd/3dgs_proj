#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Script to generate depth maps in-place for ScanNet++ sequences.
# This script reads existing data and generates undistorted_depths directly
# into each sequence's dslr folder.
# Usage:
# python3 generate_depths_inplace.py --base_dir /frozen/avg --pyopengl-platform egl
# --------------------------------------------------------
import os
import os.path as osp
import argparse
from tqdm import tqdm
import json
import pyrender
import trimesh
import trimesh.exchange.ply
import numpy as np
import PIL.Image as Image

# Set PYOPENGL_PLATFORM early to avoid display issues when importing pyrender
if 'PYOPENGL_PLATFORM' not in os.environ:
    os.environ['PYOPENGL_PLATFORM'] = 'egl'

OPENGL_TO_OPENCV = np.float32([[1, 0, 0, 0],
                               [0, -1, 0, 0],
                               [0, 0, -1, 0],
                               [0, 0, 0, 1]])

# Default values from https://github.com/scannetpp/scannetpp/blob/main/common/configs/render.yml
ZNEAR = 0.05
ZFAR = 20.0


def get_parser():
    parser = argparse.ArgumentParser(
        description='Generate depth maps in-place for ScanNet++ sequences'
    )
    parser.add_argument('--base_dir', required=True,
                        help='Base directory containing data/{sequence_id} folders (e.g., /frozen/avg)')
    parser.add_argument('--sequence_ids', nargs='*', default=None,
                        help='Optional: specific sequence IDs to process. If not provided, processes all sequences in base_dir/data/')
    parser.add_argument('--pyopengl-platform', type=str, default='egl',
                        help='PyOpenGL platform (default: egl for headless rendering)')
    parser.add_argument('--skip_existing', action='store_true',
                        help='Skip sequences that already have undistorted_depths directory')
    return parser


def load_mesh(ply_path):
    """Load mesh from PLY file."""
    with open(ply_path, 'rb') as f:
        mesh_kwargs = trimesh.exchange.ply.load_ply(f)
    return trimesh.Trimesh(**mesh_kwargs)


def get_image_size_from_path(image_path):
    """Get image dimensions from file."""
    with Image.open(image_path) as img:
        return img.size  # Returns (width, height)


def process_sequence(base_dir, sequence_id, skip_existing=False):
    """Process a single sequence to generate depth maps."""
    sequence_dir = osp.join(base_dir, 'data', sequence_id)
    dslr_dir = osp.join(sequence_dir, 'dslr')
    scans_dir = osp.join(sequence_dir, 'scans')
    
    # Check required directories
    if not osp.isdir(sequence_dir):
        print(f"Warning: Sequence directory not found: {sequence_dir}")
        return False
    if not osp.isdir(dslr_dir):
        print(f"Warning: DSLR directory not found: {dslr_dir}")
        return False
    
    # Check if already processed
    depths_dir = osp.join(dslr_dir, 'undistorted_depths')
    if skip_existing and osp.isdir(depths_dir) and len(os.listdir(depths_dir)) > 0:
        print(f"Skipping {sequence_id} - already has depth maps")
        return True
    
    # Load train_test_lists.json
    train_test_lists_path = osp.join(dslr_dir, 'train_test_lists.json')
    if not osp.isfile(train_test_lists_path):
        print(f"Warning: train_test_lists.json not found: {train_test_lists_path}")
        return False
    
    with open(train_test_lists_path, 'r') as f:
        train_test_lists = json.load(f)
    
    train_images = train_test_lists.get('train', [])
    if len(train_images) == 0:
        print(f"Warning: No training images found in {train_test_lists_path}")
        return False
    
    # Load transforms_undistorted.json
    transforms_path = osp.join(dslr_dir, 'nerfstudio', 'transforms_undistorted.json')
    if not osp.isfile(transforms_path):
        print(f"Warning: transforms_undistorted.json not found: {transforms_path}")
        return False
    
    with open(transforms_path, 'r') as f:
        transforms_data = json.load(f)
    
    # Create mapping from file_path to frame data
    file_path_to_frame = {frame['file_path']: frame for frame in transforms_data['frames']}
    
    # Get intrinsics from transforms
    # Handle case where camera_model might be a string (camera type) or dict
    camera_model = transforms_data.get('camera_model', {})
    if isinstance(camera_model, str):
        camera_model = {}

    fl_x = transforms_data.get('fl_x') or camera_model.get('fl_x')
    fl_y = transforms_data.get('fl_y') or camera_model.get('fl_y')
    cx = transforms_data.get('cx') or camera_model.get('cx')
    cy = transforms_data.get('cy') or camera_model.get('cy')
    w = transforms_data.get('w')
    h = transforms_data.get('h')
    
    if fl_x is None or fl_y is None or cx is None or cy is None:
        print(f"Warning: Missing intrinsics in {transforms_path}")
        return False
    
    # Load mesh
    ply_path = osp.join(scans_dir, 'mesh_aligned_0.05.ply')
    if not osp.isfile(ply_path):
        print(f"Warning: Mesh file not found: {ply_path}")
        return False
    
    mesh_scene = load_mesh(ply_path)
    mesh = pyrender.Mesh.from_trimesh(mesh_scene, smooth=False)
    pyrender_scene = pyrender.Scene()
    pyrender_scene.add(mesh)
    
    # Create output directory
    os.makedirs(depths_dir, exist_ok=True)
    
    # Get images directory
    images_dir = osp.join(dslr_dir, 'resized_undistorted_images')
    if not osp.isdir(images_dir):
        print(f"Warning: Images directory not found: {images_dir}")
        return False
    
    # Process each training image
    renderer = pyrender.OffscreenRenderer(0, 0)
    success_count = 0
    
    for train_file_name in tqdm(train_images, desc=f"Processing {sequence_id}", leave=False):
        # Get frame data
        if train_file_name not in file_path_to_frame:
            print(f"Warning: {train_file_name} not found in transforms_undistorted.json")
            continue
        
        frame_data = file_path_to_frame[train_file_name]
        transform_matrix = np.array(frame_data['transform_matrix'], dtype=np.float32)
        
        # Convert to cam_to_world (OpenGL convention)
        c2w = transform_matrix
        
        # Get image path and size
        image_path = osp.join(images_dir, train_file_name)
        if not osp.isfile(image_path):
            # Try with .jpg extension if .JPG doesn't exist
            if train_file_name.endswith('.JPG'):
                image_path = osp.join(images_dir, train_file_name.replace('.JPG', '.jpg'))
            if not osp.isfile(image_path):
                print(f"Warning: Image not found: {image_path}")
                continue
        
        # Get image dimensions
        img_width, img_height = get_image_size_from_path(image_path)
        
        # Scale intrinsics to match actual image dimensions
        # If transforms have w/h, scale intrinsics proportionally
        if w is not None and h is not None and (w != img_width or h != img_height):
            scale_x = img_width / w
            scale_y = img_height / h
            fl_x = fl_x * scale_x
            fl_y = fl_y * scale_y
            cx = cx * scale_x
            cy = cy * scale_y
        elif w is None or h is None:
            # If w/h not in transforms, assume intrinsics are already correct for image size
            w, h = img_width, img_height
        
        # Set up renderer
        renderer.viewport_width = img_width
        renderer.viewport_height = img_height
        
        # Create camera
        camera = pyrender.camera.IntrinsicsCamera(
            fx=fl_x, fy=fl_y, cx=cx, cy=cy,
            znear=ZNEAR, zfar=ZFAR
        )
        
        # Add camera to scene with pose
        camera_node = pyrender_scene.add(
            camera,
            pose=c2w @ OPENGL_TO_OPENCV
        )
        
        # Render depth
        try:
            depth = renderer.render(pyrender_scene, flags=pyrender.RenderFlags.DEPTH_ONLY)
        except Exception as e:
            print(f"Warning: Failed to render depth for {train_file_name}: {e}")
            pyrender_scene.remove_node(camera_node)
            continue
        
        # Remove camera node
        pyrender_scene.remove_node(camera_node)
        
        # Convert depth to uint16 (millimeters)
        depth = (depth * 1000).astype('uint16')
        
        # Optionally invalidate depth using mask if available
        masks_dir = osp.join(dslr_dir, 'resized_undistorted_masks')
        if osp.isdir(masks_dir):
            mask_filename = train_file_name.replace('.JPG', '.png').replace('.jpg', '.png')
            mask_path = osp.join(masks_dir, mask_filename)
            if osp.isfile(mask_path):
                try:
                    mask = np.array(Image.open(mask_path))
                    depth_mask = (mask < 255)
                    depth[depth_mask] = 0
                except Exception as e:
                    # If mask loading fails, continue without mask
                    pass
        
        # Save depth map
        depth_filename = train_file_name.replace('.JPG', '.png').replace('.jpg', '.png')
        depth_path = osp.join(depths_dir, depth_filename)
        Image.fromarray(depth).save(depth_path)
        
        success_count += 1
    
    # Clean up
    del pyrender_scene
    del renderer
    
    print(f"Successfully generated {success_count}/{len(train_images)} depth maps for {sequence_id}")
    return success_count > 0


def main():
    parser = get_parser()
    args = parser.parse_args()
    
    # Set PyOpenGL platform
    if args.pyopengl_platform:
        os.environ['PYOPENGL_PLATFORM'] = args.pyopengl_platform
    
    base_dir = args.base_dir
    data_dir = osp.join(base_dir, 'data')
    
    if not osp.isdir(data_dir):
        print(f"Error: Data directory not found: {data_dir}")
        return
    
    # Get list of sequences to process
    if args.sequence_ids:
        sequences = args.sequence_ids
    else:
        sequences = [d for d in os.listdir(data_dir) 
                     if osp.isdir(osp.join(data_dir, d)) and not d.startswith('.')]
        sequences.sort()
    
    print(f"Found {len(sequences)} sequences to process")
    
    # Process each sequence
    successful = 0
    failed = 0
    
    for sequence_id in tqdm(sequences, desc="Processing sequences"):
        try:
            if process_sequence(base_dir, sequence_id, args.skip_existing):
                successful += 1
            else:
                failed += 1
        except Exception as e:
            print(f"Error processing {sequence_id}: {e}")
            failed += 1
    
    print(f"\nCompleted: {successful} successful, {failed} failed")


if __name__ == '__main__':
    main()

