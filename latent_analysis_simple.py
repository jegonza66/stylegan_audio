#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Original Simple Latent Space Analyzer for Audio-Visual Mapping
Analyzes how each of the 512 latent dimensions affects image generation
to identify the most visually impactful dimensions for audio mapping.
"""

import numpy as np
import torch
import PIL.Image
import os
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
import pickle
import dnnlib
import legacy

class LatentAnalyzer:
    def __init__(self, network_pkl_path):
        """
        Initialize the analyzer with a trained StyleGAN network
        
        Args:
            network_pkl_path: Path to the .pkl file containing the trained network
        """
        print(f"Loading network from {network_pkl_path}...")
        
        # Load the network
        with open(network_pkl_path, 'rb') as f:
            self.G = pickle.load(f)['G_ema'].cuda()  # Move to GPU if available
        
        print(f"Network loaded. Latent dimension: {self.G.z_dim}")
        print(f"Image resolution: {self.G.img_resolution}x{self.G.img_resolution}")
        
        # Generate a base latent vector (we'll modify individual dimensions)
        self.base_latent = self._generate_base_latent()
        
    def _generate_base_latent(self):
        """Generate a base latent vector to use as reference"""
        # Generate a random seed or use a fixed one for reproducibility
        torch.manual_seed(42)  # Fixed seed for reproducible results
        z = torch.randn([1, self.G.z_dim]).cuda()
        
        # Convert to W space (intermediate latent space)
        with torch.no_grad():
            w = self.G.mapping(z, None)
        
        return w
    
    def analyze_dimension_impact(self, dim_idx, variation_range=(-2.0, 2.0), num_steps=9):
        """
        Analyze how varying a specific latent dimension affects the output
        
        Args:
            dim_idx: Index of the latent dimension to analyze (0-511)
            variation_range: Range of variation to apply to the dimension
            num_steps: Number of steps to sample within the range
            
        Returns:
            images: List of generated images
            values: List of values applied to the dimension
        """
        images = []
        values = np.linspace(variation_range[0], variation_range[1], num_steps)
        
        with torch.no_grad():
            for value in values:
                # Copy base latent and modify the specific dimension
                modified_latent = self.base_latent.clone()
                modified_latent[0, 0, dim_idx] = value  # Modify dimension across all layers
                
                # Generate image
                img = self.G.synthesis(modified_latent, noise_mode='const')
                
                # Convert to PIL Image
                img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
                img = PIL.Image.fromarray(img[0].cpu().numpy(), 'RGB')
                images.append(img)
        
        return images, values
    
    def calculate_visual_impact_score(self, images):
        """
        Calculate a visual impact score based on image differences
        
        Args:
            images: List of PIL Images showing dimension variation
            
        Returns:
            score: Numerical score indicating visual impact
        """
        # Convert images to numpy arrays
        img_arrays = [np.array(img) for img in images]
        
        # Calculate variance across the dimension variation
        stacked = np.stack(img_arrays, axis=0)  # Shape: (num_steps, height, width, channels)
        
        # Calculate pixel-wise variance across the variation
        pixel_variance = np.var(stacked, axis=0)
        
        # Average variance across spatial dimensions and channels
        total_variance = np.mean(pixel_variance)
        
        # Also calculate structural similarity changes
        center_idx = len(images) // 2
        center_img = img_arrays[center_idx]
        
        # Calculate mean absolute difference from center image
        mad_scores = []
        for img_array in img_arrays:
            mad = np.mean(np.abs(img_array.astype(float) - center_img.astype(float)))
            mad_scores.append(mad)
        
        max_mad = max(mad_scores)
        
        # Combine variance and MAD for final score
        impact_score = total_variance * 0.7 + max_mad * 0.3
        
        return impact_score
    
    def analyze_all_dimensions(self, output_dir="latent_analysis", sample_dims=None):
        """
        Analyze impact of all latent dimensions (or a sample)
        
        Args:
            output_dir: Directory to save analysis results
            sample_dims: List of dimensions to analyze, or None for all
        """
        os.makedirs(output_dir, exist_ok=True)
        
        if sample_dims is None:
            # Analyze all dimensions (this will take a while!)
            dims_to_analyze = range(self.G.z_dim)
        else:
            dims_to_analyze = sample_dims
        
        print(f"Analyzing {len(dims_to_analyze)} dimensions...")
        
        impact_scores = {}
        
        for dim_idx in tqdm(dims_to_analyze, desc="Analyzing dimensions"):
            # Analyze this dimension
            images, values = self.analyze_dimension_impact(dim_idx)
            
            # Calculate impact score
            impact_score = self.calculate_visual_impact_score(images)
            impact_scores[dim_idx] = impact_score
            
            # Save visualization for high-impact dimensions
            if len(dims_to_analyze) <= 50:  # Only save visuals for small samples
                self._save_dimension_visualization(dim_idx, images, values, impact_score, output_dir)
        
        # Save impact scores
        scores_path = os.path.join(output_dir, "impact_scores.json")
        with open(scores_path, 'w') as f:
            json.dump(impact_scores, f, indent=2)
        
        # Create summary report
        self._create_summary_report(impact_scores, output_dir)
        
        return impact_scores
    
    def _save_dimension_visualization(self, dim_idx, images, values, score, output_dir):
        """Save a visualization showing the effect of varying a dimension"""
        fig = plt.figure(figsize=(15, 3))
        
        for i, (img, val) in enumerate(zip(images, values)):
            ax = fig.add_subplot(1, len(images), i + 1)
            ax.imshow(img)
            ax.set_title(f'{val:.2f}')
            ax.axis('off')
        
        fig.suptitle(f'Dimension {dim_idx} (Impact: {score:.2f})', fontsize=14)
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f'dim_{dim_idx:03d}_score_{score:.2f}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _create_summary_report(self, impact_scores, output_dir):
        """Create a summary report of the most impactful dimensions"""
        sorted_dims = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot top 20 dimensions
        top_20 = sorted_dims[:20]
        dims, scores = zip(*top_20)
        
        ax1.bar(range(len(dims)), scores)
        ax1.set_xlabel('Dimension Rank')
        ax1.set_ylabel('Impact Score')
        ax1.set_title('Top 20 Most Impactful Latent Dimensions')
        ax1.set_xticks(range(len(dims)))
        ax1.set_xticklabels([f'#{d}' for d in dims], rotation=45)
        
        # Plot histogram of all scores
        all_scores = list(impact_scores.values())
        ax2.hist(all_scores, bins=30, alpha=0.7)
        ax2.set_xlabel('Impact Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Impact Scores')
        ax2.axvline(np.mean(all_scores), color='red', linestyle='--', label=f'Mean: {np.mean(all_scores):.2f}')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'summary_report.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        # Create text report
        report_path = os.path.join(output_dir, 'impact_report.txt')
        with open(report_path, 'w') as f:
            f.write("LATENT DIMENSION IMPACT ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("TOP 50 MOST IMPACTFUL DIMENSIONS:\n")
            f.write("-" * 30 + "\n")
            for i, (dim, score) in enumerate(sorted_dims[:50]):
                f.write(f"{i+1:2d}. Dimension {dim:3d}: {score:8.2f}\n")
            
            f.write(f"\nSTATISTICS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total dimensions analyzed: {len(impact_scores)}\n")
            f.write(f"Mean impact score: {np.mean(all_scores):.2f}\n")
            f.write(f"Std deviation: {np.std(all_scores):.2f}\n")
            f.write(f"Max impact score: {max(all_scores):.2f} (Dimension {sorted_dims[0][0]})\n")
            f.write(f"Min impact score: {min(all_scores):.2f} (Dimension {sorted_dims[-1][0]})\n")
        
        print(f"Analysis complete! Results saved to: {output_dir}")
        print(f"Top 5 most impactful dimensions: {[dim for dim, _ in sorted_dims[:5]]}")

def create_audio_mapping_weights(impact_scores, top_n=50):
    """
    Create weights for audio-to-latent mapping based on impact analysis
    
    Args:
        impact_scores: Dictionary of dimension -> impact score
        top_n: Number of top dimensions to prioritize
        
    Returns:
        weights: Array of weights for each dimension
    """
    # Sort dimensions by impact
    sorted_dims = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Create weights array
    weights = np.zeros(512)
    
    # Assign higher weights to more impactful dimensions
    for i, (dim, score) in enumerate(sorted_dims[:top_n]):
        # Exponential decay: top dimensions get much higher weights
        weight = np.exp(-i / (top_n / 4))  # Decay factor
        weights[dim] = weight
    
    # Normalize weights
    weights = weights / np.sum(weights) * top_n
    
    return weights

if __name__ == "__main__":
    # Configuration
    NETWORK_PATH = "./checkpoints/scifi.pkl"
    OUTPUT_DIR = "./latent_analysis_simple"
    
    # For quick testing, analyze only a sample of dimensions
    # Set to None to analyze all 512 dimensions (takes much longer)
    SAMPLE_DIMS = list(range(0, 512, 10))  # Every 10th dimension for quick test
    # SAMPLE_DIMS = None  # Uncomment this to analyze all dimensions
    
    # Initialize analyzer
    try:
        analyzer = LatentAnalyzer(NETWORK_PATH)
        
        print("Starting simple latent space analysis...")
        print("This will identify the most visually impactful dimensions...")
        print(f"Analysis will be saved to: {OUTPUT_DIR}")
        
        # Run analysis
        impact_scores = analyzer.analyze_all_dimensions(
            output_dir=OUTPUT_DIR,
            sample_dims=SAMPLE_DIMS
        )
        
        # Create audio mapping weights
        print("\nCreating audio mapping weights...")
        weights = create_audio_mapping_weights(impact_scores, top_n=50)
        weights_path = os.path.join(OUTPUT_DIR, "audio_mapping_weights.npy")
        np.save(weights_path, weights)
        
        print(f"\n✅ Analysis complete!")
        print(f"Weights saved to: {weights_path}")
        print(f"\nTo use these weights in your audio processor:")
        print(f"1. Copy {weights_path}")
        print(f"   to: ./latent_analysis/audio_mapping_weights.npy")
        print(f"2. Or update WEIGHTS_PATH in audio_processor_latent.py")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have the correct network path and sufficient GPU memory.")
