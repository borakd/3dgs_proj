import json
import logging
import os
import sys

import cv2
import numpy as np

# Add dust3r to the sys.path
sys.path.append('src/dust3r_src')
from data.data import crop_resize_if_necessary, DUST3RSplattingDataset, DUST3RSplattingTestDataset
from src.mast3r_src.dust3r.dust3r.utils.image import imread_cv2

logger = logging.getLogger(__name__)


class ScanNetPPData():

    def __init__(self, root, stage):

        self.root = root
        self.stage = stage
        self.png_depth_scale = 1000.0

        # Dictionaries to store the data for each scene
        self.color_paths = {}
        self.depth_paths = {}
        self.intrinsics = {}
        self.c2ws = {}

        # Fetch the sequences to use
        if stage == "train":
            # Try new structure first, fallback to old structure for compatibility
            sequence_file = os.path.join(self.root, "splits", "nvs_sem_train.txt")
            if not os.path.exists(sequence_file):
                sequence_file = os.path.join(self.root, "raw", "splits", "nvs_sem_train.txt")
            bad_scenes = ['303745abc7']
        elif stage == "val" or stage == "test":
            # Try new structure first, fallback to old structure for compatibility
            sequence_file = os.path.join(self.root, "splits", "nvs_sem_val.txt")
            if not os.path.exists(sequence_file):
                sequence_file = os.path.join(self.root, "raw", "splits", "nvs_sem_val.txt")
            bad_scenes = ['cc5237fd77']
        with open(sequence_file, "r") as f:
            self.sequences = f.read().splitlines()

        # Remove scenes that have frames with no valid depths
        logger.info(f"Removing scenes that have frames with no valid depths: {bad_scenes}")
        self.sequences = [s for s in self.sequences if s not in bad_scenes]

        P = np.array([
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1]]
        ).astype(np.float32)

        # Collect information for every sequence
        scenes_with_no_good_frames = []
        for sequence in self.sequences:

            # Try new structure first: {root}/data/{sequence}
            # Fallback to old structure: {root}/raw/data/{sequence} and {root}/processed/{sequence}
            input_data_folder = os.path.join(self.root, 'data', sequence)
            input_raw_folder = os.path.join(self.root, 'raw', 'data', sequence)
            input_processed_folder = os.path.join(self.root, 'processed', sequence)
            
            # Determine which structure to use
            processed_base_folder = None
            if os.path.exists(input_data_folder):
                # New structure: everything is in {root}/data/{sequence}
                base_folder = input_data_folder
                processed_base_folder = input_data_folder  # Same folder for new structure
            elif os.path.exists(input_raw_folder) and os.path.exists(input_processed_folder):
                # Old structure: separate raw and processed folders
                base_folder = input_raw_folder
                processed_base_folder = input_processed_folder
            else:
                logger.warning(f"Could not find data folder for sequence {sequence}. Tried: {input_data_folder}, {input_raw_folder}")
                scenes_with_no_good_frames.append(sequence)
                continue

            # Load Train & Test Splits
            frame_file = os.path.join(base_folder, "dslr", "train_test_lists.json")
            if not os.path.exists(frame_file):
                logger.warning(f"Could not find train_test_lists.json for sequence {sequence} at {frame_file}")
                scenes_with_no_good_frames.append(sequence)
                continue
            with open(frame_file, "r") as f:
                train_test_list = json.load(f)

            # Camera Metadata - use processed_base_folder (works for both structures)
            cams_metadata_path = os.path.join(processed_base_folder, "dslr", "nerfstudio", "transforms_undistorted.json")
            
            if not os.path.exists(cams_metadata_path):
                logger.warning(f"Could not find transforms_undistorted.json for sequence {sequence} at {cams_metadata_path}")
                scenes_with_no_good_frames.append(sequence)
                continue
            with open(cams_metadata_path, "r") as f:
                cams_metadata = json.load(f)

            # Load the nerfstudio/transforms.json file to check whether each image is blurry
            nerfstudio_transforms_path = os.path.join(base_folder, "dslr", "nerfstudio", "transforms.json")
            if not os.path.exists(nerfstudio_transforms_path):
                logger.warning(f"Could not find transforms.json for sequence {sequence} at {nerfstudio_transforms_path}")
                scenes_with_no_good_frames.append(sequence)
                continue
            with open(nerfstudio_transforms_path, "r") as f:
                nerfstudio_transforms = json.load(f)

            # Create a reverse mapping from image name to the frame information and nerfstudio transform
            # (as transforms_undistorted.json does not store the frames in the same order as train_test_lists.json)
            file_path_to_frame_metadata = {}
            file_path_to_nerfstudio_transform = {}
            for frame in cams_metadata["frames"]:
                file_path_to_frame_metadata[frame["file_path"]] = frame
            for frame in nerfstudio_transforms["frames"]:
                file_path_to_nerfstudio_transform[frame["file_path"]] = frame

            # Fetch the pose for every frame
            sequence_color_paths = []
            sequence_depth_paths = []
            sequence_c2ws = []
            
            # Determine image and depth base paths - use processed_base_folder (works for both structures)
            images_base = os.path.join(processed_base_folder, "dslr", "undistorted_images")
            depths_base = os.path.join(processed_base_folder, "dslr", "undistorted_depths")
            
            for train_file_name in train_test_list["train"]:
                is_bad = file_path_to_nerfstudio_transform[train_file_name]["is_bad"]
                if is_bad:
                    continue
                color_path = os.path.join(images_base, train_file_name)
                depth_path = os.path.join(depths_base, train_file_name.replace('.JPG', '.png'))
                
                # Check if both image and depth files actually exist before adding them
                if not os.path.isfile(color_path):
                    # Try alternative extension (.jpg vs .JPG) or alternative directory
                    if train_file_name.endswith('.JPG'):
                        color_path_alt = os.path.join(images_base, train_file_name.replace('.JPG', '.jpg'))
                        if os.path.isfile(color_path_alt):
                            color_path = color_path_alt
                        else:
                            # Try resized_undistorted_images as fallback
                            resized_images_base = os.path.join(processed_base_folder, "dslr", "resized_undistorted_images")
                            color_path_resized = os.path.join(resized_images_base, train_file_name)
                            if os.path.isfile(color_path_resized):
                                color_path = color_path_resized
                            else:
                                logger.debug(f"Image file not found: {color_path}, skipping frame")
                                continue
                    else:
                        logger.debug(f"Image file not found: {color_path}, skipping frame")
                        continue
                
                if not os.path.isfile(depth_path):
                    # Try alternative extension or alternative directory
                    depth_path_alt = depth_path.replace('.png', '.PNG')
                    if os.path.isfile(depth_path_alt):
                        depth_path = depth_path_alt
                    else:
                        logger.debug(f"Depth file not found: {depth_path}, skipping frame")
                        continue
                
                # Only add paths if both files exist
                sequence_color_paths.append(color_path)
                sequence_depth_paths.append(depth_path)
                frame_metadata = file_path_to_frame_metadata[train_file_name]
                c2w = np.array(frame_metadata["transform_matrix"], dtype=np.float32)
                c2w = P @ c2w @ P.T
                sequence_c2ws.append(c2w)

            if len(sequence_color_paths) == 0:
                logger.info(f"No good frames for sequence: {sequence}")
                scenes_with_no_good_frames.append(sequence)
                continue

            # Get the intrinsics data for the frame
            K = np.eye(4, dtype=np.float32)
            K[0, 0] = cams_metadata["fl_x"]
            K[1, 1] = cams_metadata["fl_y"]
            K[0, 2] = cams_metadata["cx"]
            K[1, 2] = cams_metadata["cy"]

            self.color_paths[sequence] = sequence_color_paths
            self.depth_paths[sequence] = sequence_depth_paths
            self.c2ws[sequence] = sequence_c2ws
            self.intrinsics[sequence] = K

        # Remove scenes with no good frames
        self.sequences = [s for s in self.sequences if s not in scenes_with_no_good_frames]

    def get_view(self, sequence, view_idx, resolution):

        # RGB Image
        rgb_path = self.color_paths[sequence][view_idx]
        rgb_image = imread_cv2(rgb_path)

        # Depthmap
        depth_path = self.depth_paths[sequence][view_idx]
        depthmap = imread_cv2(depth_path, cv2.IMREAD_UNCHANGED)
        depthmap = depthmap.astype(np.float32)
        depthmap = depthmap / self.png_depth_scale

        # C2W Pose
        c2w = self.c2ws[sequence][view_idx]

        # Camera Intrinsics
        intrinsics = self.intrinsics[sequence]

        # Resize
        rgb_image, depthmap, intrinsics = crop_resize_if_necessary(
            rgb_image, depthmap, intrinsics, resolution
        )

        view = {
            'original_img': rgb_image,
            'depthmap': depthmap,
            'camera_pose': c2w,
            'camera_intrinsics': intrinsics,
            'dataset': 'scannet++',
            'label': f"scannet++/{sequence}",
            'instance': f'{view_idx}',
            'is_metric_scale': True,
            'sky_mask': depthmap <= 0.0,
        }
        return view


def get_scannet_dataset(root, stage, resolution, num_epochs_per_epoch=1):

    data = ScanNetPPData(root, stage)

    coverage = {}
    coverage_dir = './data/scannetpp/coverage'
    
    # Try to load coverage files, but make it optional
    # If coverage files are missing, create a default structure that allows sampling to work
    # (sampling will fall back to best views when overlaps are low)
    for sequence in data.sequences:
        coverage_file = os.path.join(coverage_dir, f'{sequence}.json')
        if os.path.exists(coverage_file):
            try:
                with open(coverage_file, 'r') as f:
                    sequence_coverage = json.load(f)
                coverage[sequence] = sequence_coverage.get(sequence, {})
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Error loading coverage file {coverage_file}: {e}. Using default coverage structure.")
                # Create default coverage structure: all overlaps = 0.5 (medium overlap)
                # This allows sampling to work, though it won't be optimal
                num_frames = len(data.color_paths[sequence])
                coverage[sequence] = {
                    i: {j: 0.5 for j in range(num_frames) if i != j}
                    for i in range(num_frames)
                }
        else:
            logger.info(f"Coverage file not found for sequence {sequence}: {coverage_file}. Using default coverage structure.")
            # Create default coverage structure: all overlaps = 0.5 (medium overlap)
            # This allows sampling to work, though it won't be optimal
            num_frames = len(data.color_paths[sequence])
            coverage[sequence] = {
                i: {j: 0.5 for j in range(num_frames) if i != j}
                for i in range(num_frames)
            }
    
    if not os.path.exists(coverage_dir):
        logger.info(f"Coverage directory not found: {coverage_dir}. Using default coverage structure for all sequences.")

    dataset = DUST3RSplattingDataset(
        data,
        coverage,
        resolution,
        num_epochs_per_epoch=num_epochs_per_epoch,
    )

    return dataset


def get_scannet_test_dataset(root, alpha, beta, resolution, use_every_n_sample=100):

    data = ScanNetPPData(root, 'val')

    samples_file = f'data/scannetpp/test_set_{alpha}_{beta}.json'
    
    # Check if test set file exists
    if not os.path.exists(samples_file):
        logger.warning(f"Test set file not found: {samples_file}")
        logger.info("Falling back to using training dataset structure for validation (will sample views dynamically)")
        # Fallback: use training dataset structure for validation
        # This allows validation to work even without pre-computed test samples
        coverage = {}
        coverage_dir = './data/scannetpp/coverage'
        
        # Create default coverage structure (same as training dataset)
        for sequence in data.sequences:
            if sequence in data.color_paths:
                num_frames = len(data.color_paths[sequence])
                coverage[sequence] = {
                    i: {j: 0.5 for j in range(num_frames) if i != j}
                    for i in range(num_frames)
                }
        
        # Use training dataset structure for validation
        dataset = DUST3RSplattingDataset(
            data,
            coverage,
            resolution,
            num_epochs_per_epoch=1,  # Use fewer samples for validation
        )
        return dataset
    
    # If test set file exists, use it
    print(f"Loading samples from: {samples_file}")
    with open(samples_file, 'r') as f:
        samples = json.load(f)
    samples = samples[::use_every_n_sample]

    dataset = DUST3RSplattingTestDataset(data, samples, resolution)

    return dataset
