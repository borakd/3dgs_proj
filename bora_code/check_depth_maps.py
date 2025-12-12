import os
import sys
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.scannetpp.scannetpp import ScanNetPPData

# Initialize the dataset (this loads all the paths)
root = "/media/bora/Extreme Pro/new_proj/scannetpp_small"
data = ScanNetPPData(root, 'train')

print("=" * 80)
print("COMPREHENSIVE DEPTH MAP ANALYSIS")
print("=" * 80)
print(f"Root directory: {root}")
print(f"Total sequences: {len(data.sequences)}")
print("=" * 80)
print()

# Statistics to collect
all_stats = {
    'total_sequences': len(data.sequences),
    'total_views': 0,
    'missing_depth_files': 0,
    'all_zero_depths': 0,
    'valid_depths': 0,
    'sequence_stats': {}
}

# Iterate through all sequences
for sequence in tqdm(data.sequences, desc="Processing sequences"):
    if sequence not in data.depth_paths or sequence not in data.color_paths:
        continue
    
    sequence_stats = {
        'total_views': len(data.depth_paths[sequence]),
        'missing_depth_files': 0,
        'all_zero_depths': 0,
        'valid_depths': 0,
        'problematic_views': []  # List of (view_idx, reason) tuples
    }
    
    all_stats['total_views'] += sequence_stats['total_views']
    
    # Iterate through all views for this sequence
    for view_idx in range(len(data.depth_paths[sequence])):
        depth_path = data.depth_paths[sequence][view_idx]
        
        # Check if depth file exists
        if not os.path.exists(depth_path):
            sequence_stats['missing_depth_files'] += 1
            all_stats['missing_depth_files'] += 1
            sequence_stats['problematic_views'].append((view_idx, 'missing_file'))
            continue
        
        # Load and analyze depth map
        try:
            depth = np.array(Image.open(depth_path))
            
            # Check if depth is all zeros
            if (depth == 0).all():
                sequence_stats['all_zero_depths'] += 1
                all_stats['all_zero_depths'] += 1
                sequence_stats['problematic_views'].append((view_idx, 'all_zero'))
            elif (depth > 0).any():
                # Valid depth map
                non_zero_pct = 100 * (depth > 0).sum() / depth.size
                sequence_stats['valid_depths'] += 1
                all_stats['valid_depths'] += 1
                
                # Check if it's a borderline case (very few valid pixels)
                if non_zero_pct < 1.0:  # Less than 1% valid pixels
                    sequence_stats['problematic_views'].append((view_idx, f'low_valid_{non_zero_pct:.1f}%'))
        except Exception as e:
            sequence_stats['problematic_views'].append((view_idx, f'load_error: {str(e)}'))
    
    # Store stats for this sequence
    all_stats['sequence_stats'][sequence] = sequence_stats

# Print summary statistics
print("\n" + "=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)
print(f"Total sequences analyzed: {all_stats['total_sequences']}")
print(f"Total views analyzed: {all_stats['total_views']}")
print(f"Missing depth files: {all_stats['missing_depth_files']} ({100 * all_stats['missing_depth_files'] / max(all_stats['total_views'], 1):.1f}%)")
print(f"All-zero depth maps: {all_stats['all_zero_depths']} ({100 * all_stats['all_zero_depths'] / max(all_stats['total_views'], 1):.1f}%)")
print(f"Valid depth maps: {all_stats['valid_depths']} ({100 * all_stats['valid_depths'] / max(all_stats['total_views'], 1):.1f}%)")
print("=" * 80)

# Print per-sequence breakdown
print("\n" + "=" * 80)
print("PER-SEQUENCE BREAKDOWN")
print("=" * 80)

# Sort sequences by number of problematic views
sorted_sequences = sorted(
    all_stats['sequence_stats'].items(),
    key=lambda x: len(x[1]['problematic_views']),
    reverse=True
)

print(f"\n{'Sequence':<20} {'Total':<8} {'Missing':<8} {'All-Zero':<10} {'Valid':<8} {'Problematic':<12}")
print("-" * 80)

for sequence, stats in sorted_sequences:
    problematic_count = len(stats['problematic_views'])
    print(f"{sequence:<20} {stats['total_views']:<8} {stats['missing_depth_files']:<8} "
          f"{stats['all_zero_depths']:<10} {stats['valid_depths']:<8} {problematic_count:<12}")

# Print most problematic sequences
print("\n" + "=" * 80)
print("MOST PROBLEMATIC SEQUENCES (Top 10)")
print("=" * 80)

for sequence, stats in sorted_sequences[:10]:
    if len(stats['problematic_views']) == 0:
        break
    
    print(f"\nSequence: {sequence}")
    print(f"  Total views: {stats['total_views']}")
    print(f"  Missing files: {stats['missing_depth_files']}")
    print(f"  All-zero depths: {stats['all_zero_depths']}")
    print(f"  Valid depths: {stats['valid_depths']}")
    print(f"  Problematic views: {len(stats['problematic_views'])}")
    
    # Show first 10 problematic views
    if len(stats['problematic_views']) > 0:
        print(f"  Sample problematic views:")
        for view_idx, reason in stats['problematic_views'][:10]:
            print(f"    View {view_idx}: {reason}")
        if len(stats['problematic_views']) > 10:
            print(f"    ... and {len(stats['problematic_views']) - 10} more")

# Print sequences with good depth maps
print("\n" + "=" * 80)
print("SEQUENCES WITH GOOD DEPTH MAPS (100% valid)")
print("=" * 80)

good_sequences = [
    (seq, stats) for seq, stats in all_stats['sequence_stats'].items()
    if stats['all_zero_depths'] == 0 and stats['missing_depth_files'] == 0 and stats['valid_depths'] > 0
]

if good_sequences:
    print(f"Found {len(good_sequences)} sequences with all valid depth maps:")
    for sequence, stats in sorted(good_sequences, key=lambda x: x[1]['total_views'], reverse=True):
        print(f"  {sequence}: {stats['valid_depths']} valid views")
else:
    print("No sequences found with 100% valid depth maps.")

# Save detailed report to JSON
output_file = "/media/bora/Extreme Pro/new_proj/depth_analysis_report.json"
with open(output_file, 'w') as f:
    json.dump(all_stats, f, indent=2)

print(f"\n" + "=" * 80)
print(f"Detailed report saved to: {output_file}")
print("=" * 80)