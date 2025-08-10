#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Latent Space Analyzer for Audio-Visual Mapping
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
    
    def detect_spatial_vs_stylistic(self, images):
        """
        Detect if a dimension causes spatial movement vs stylistic changes
        
        Args:
            images: List of PIL Images showing dimension variation
            
        Returns:
            spatial_score: Higher values indicate spatial movement
            stylistic_score: Higher values indicate color/texture changes
        """
        img_arrays = [np.array(img) for img in images]
        center_idx = len(images) // 2
        center_img = img_arrays[center_idx]
        
        spatial_scores = []
        stylistic_scores = []
        
        for img_array in img_arrays:
            if np.array_equal(img_array, center_img):
                continue
            
            # Detect spatial movement using simple image correlation
            # If images are just shifted/rotated, correlation will be high but MSE will be high
            center_gray = np.mean(center_img, axis=2)
            img_gray = np.mean(img_array, axis=2)
            
            # Calculate normalized cross-correlation
            correlation = np.corrcoef(center_gray.flatten(), img_gray.flatten())[0, 1]
            
            # Calculate MSE
            mse = np.mean((center_img.astype(float) - img_array.astype(float)) ** 2)
            
            # High correlation + high MSE suggests spatial movement
            # Low correlation + high MSE suggests stylistic changes
            if not np.isnan(correlation):
                spatial_score = correlation * mse / 1000  # Normalize MSE
                stylistic_score = (1 - correlation) * mse / 1000
            else:
                spatial_score = 0
                stylistic_score = mse / 1000
            
            spatial_scores.append(spatial_score)
            stylistic_scores.append(stylistic_score)
        
        return np.mean(spatial_scores) if spatial_scores else 0, np.mean(stylistic_scores) if stylistic_scores else 0
    
    def analyze_all_dimensions(self, output_dir="latent_analysis", sample_dims=None):
        """
        Analyze impact of all latent dimensions (or a sample) and categorize by effect type
        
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
        
        print(f"Analyzing {len(dims_to_analyze)} dimensions with spatial/stylistic categorization...")
        
        impact_scores = {}
        spatial_scores = {}
        stylistic_scores = {}
        dimension_categories = {}
        
        for dim_idx in tqdm(dims_to_analyze, desc="Analyzing dimensions"):
            # Analyze this dimension
            images, values = self.analyze_dimension_impact(dim_idx)
            
            # Calculate impact score
            impact_score = self.calculate_visual_impact_score(images)
            spatial_score, stylistic_score = self.detect_spatial_vs_stylistic(images)
            
            impact_scores[dim_idx] = impact_score
            spatial_scores[dim_idx] = spatial_score
            stylistic_scores[dim_idx] = stylistic_score
            
            # Categorize dimension
            if spatial_score > stylistic_score * 1.5:
                category = "spatial"
            elif stylistic_score > spatial_score * 1.5:
                category = "stylistic"
            else:
                category = "mixed"
            
            dimension_categories[dim_idx] = category
            
            # Save visualization for high-impact dimensions
            if len(dims_to_analyze) <= 50:  # Only save visuals for small samples
                self._save_dimension_visualization(dim_idx, images, values, impact_score, output_dir, category)
        
        # Save all scores
        scores_data = {
            'impact_scores': impact_scores,
            'spatial_scores': spatial_scores,
            'stylistic_scores': stylistic_scores,
            'categories': dimension_categories
        }
        
        scores_path = os.path.join(output_dir, "detailed_analysis.json")
        with open(scores_path, 'w') as f:
            json.dump(scores_data, f, indent=2)
        
        # Create summary report with categorization
        self._create_summary_report_with_categories(impact_scores, spatial_scores, stylistic_scores, dimension_categories, output_dir)
        
        return impact_scores, spatial_scores, stylistic_scores, dimension_categories
    
    def _save_dimension_visualization(self, dim_idx, images, values, score, output_dir, category="unknown"):
        """Save a visualization showing the effect of varying a dimension"""
        fig = plt.figure(figsize=(15, 3))
        
        for i, (img, val) in enumerate(zip(images, values)):
            ax = fig.add_subplot(1, len(images), i + 1)
            ax.imshow(img)
            ax.set_title(f'{val:.2f}')
            ax.axis('off')
        
        # Color-code title by category
        color = {'spatial': 'red', 'stylistic': 'green', 'mixed': 'orange'}.get(category, 'black')
        fig.suptitle(f'Dimension {dim_idx} - {category.upper()} (Impact: {score:.2f})', 
                    fontsize=14, color=color)
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f'dim_{dim_idx:03d}_{category}_score_{score:.2f}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _create_summary_report_with_categories(self, impact_scores, spatial_scores, stylistic_scores, categories, output_dir):
        """Create enhanced summary report with spatial/stylistic categorization"""
        
        # Categorize dimensions
        spatial_dims = [dim for dim, cat in categories.items() if cat == "spatial"]
        stylistic_dims = [dim for dim, cat in categories.items() if cat == "stylistic"] 
        mixed_dims = [dim for dim, cat in categories.items() if cat == "mixed"]
        
        # Sort dimensions by impact score
        sorted_dims = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Create summary plot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Category distribution
        cat_counts = [len(spatial_dims), len(stylistic_dims), len(mixed_dims)]
        colors = ['red', 'green', 'orange']
        ax1.bar(['Spatial', 'Stylistic', 'Mixed'], cat_counts, color=colors, alpha=0.7)
        ax1.set_title('Dimension Categories')
        ax1.set_ylabel('Number of Dimensions')
        
        # Plot 2: Top stylistic dimensions (these are what we want!)
        stylistic_with_scores = [(dim, impact_scores[dim]) for dim in stylistic_dims]
        stylistic_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        if stylistic_with_scores:
            top_stylistic = stylistic_with_scores[:15]
            dims, scores = zip(*top_stylistic)
            ax2.bar(range(len(dims)), scores, color='green', alpha=0.7)
            ax2.set_title('Top Stylistic Dimensions (GOOD for Audio)')
            ax2.set_xlabel('Dimension Rank')
            ax2.set_ylabel('Impact Score')
            ax2.set_xticks(range(len(dims)))
            ax2.set_xticklabels([f'{d}' for d in dims], rotation=45)
        
        # Plot 3: Spatial vs Stylistic scores scatter
        all_dims = list(impact_scores.keys())
        spatial_vals = [spatial_scores[dim] for dim in all_dims]
        stylistic_vals = [stylistic_scores[dim] for dim in all_dims]
        cat_colors = [{'spatial': 'red', 'stylistic': 'green', 'mixed': 'orange'}[categories[dim]] for dim in all_dims]
        
        ax3.scatter(spatial_vals, stylistic_vals, c=cat_colors, alpha=0.6)
        ax3.set_xlabel('Spatial Score (BAD for Audio)')
        ax3.set_ylabel('Stylistic Score (GOOD for Audio)')
        ax3.set_title('Spatial vs Stylistic Effects')
        ax3.plot([0, max(spatial_vals)], [0, max(spatial_vals)], 'k--', alpha=0.3, label='Equal line')
        
        # Plot 4: Impact scores by category
        spatial_impacts = [impact_scores[dim] for dim in spatial_dims]
        stylistic_impacts = [impact_scores[dim] for dim in stylistic_dims]
        mixed_impacts = [impact_scores[dim] for dim in mixed_dims]
        
        ax4.hist([spatial_impacts, stylistic_impacts, mixed_impacts], 
                bins=15, alpha=0.7, color=['red', 'green', 'orange'], 
                label=['Spatial (avoid)', 'Stylistic (use)', 'Mixed'])
        ax4.set_xlabel('Impact Score')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Impact Distribution by Category')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'categorized_analysis.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save detailed text report
        report_path = os.path.join(output_dir, 'categorized_report.txt')
        with open(report_path, 'w') as f:
            f.write("SPATIAL vs STYLISTIC LATENT DIMENSION ANALYSIS\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("SUMMARY:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Spatial dimensions (cause movement):      {len(spatial_dims)}\n")
            f.write(f"Stylistic dimensions (cause style changes): {len(stylistic_dims)}\n")
            f.write(f"Mixed dimensions:                         {len(mixed_dims)}\n\n")
            
            f.write("TOP 20 STYLISTIC DIMENSIONS (BEST FOR AUDIO):\n")
            f.write("-" * 50 + "\n")
            for i, (dim, score) in enumerate(stylistic_with_scores[:20]):
                spatial_sc = spatial_scores[dim]
                stylistic_sc = stylistic_scores[dim]
                f.write(f"{i+1:2d}. Dim {dim:3d}: Impact={score:6.1f}, Stylistic={stylistic_sc:6.1f}, Spatial={spatial_sc:6.1f}\n")
            
            f.write(f"\nSPATIAL DIMENSIONS TO AVOID:\n")
            f.write("-" * 30 + "\n")
            spatial_with_scores = [(dim, spatial_scores[dim]) for dim in spatial_dims]
            spatial_with_scores.sort(key=lambda x: x[1], reverse=True)
            for dim, spatial_sc in spatial_with_scores[:15]:
                stylistic_sc = stylistic_scores[dim]
                impact_sc = impact_scores[dim]
                f.write(f"Dim {dim:3d}: Spatial={spatial_sc:6.1f}, Stylistic={stylistic_sc:6.1f}, Impact={impact_sc:6.1f}\n")
        
        print(f"Categorized analysis complete!")
        print(f"Found {len(stylistic_dims)} stylistic dimensions (good for audio)")
        print(f"Found {len(spatial_dims)} spatial dimensions (avoid for audio)")
    
    def _create_summary_report(self, impact_scores, output_dir):
        """Create a summary report of the most impactful dimensions (legacy function)"""
        # Keep original function for backward compatibility
        sorted_dims = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        top_20 = sorted_dims[:20]
        dims, scores = zip(*top_20)
        
        ax1.bar(range(len(dims)), scores)
        ax1.set_xlabel('Dimension Rank')
        ax1.set_ylabel('Impact Score')
        ax1.set_title('Top 20 Most Impactful Latent Dimensions')
        ax1.set_xticks(range(len(dims)))
        ax1.set_xticklabels([f'#{d}' for d in dims], rotation=45)
        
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

def create_anti_spatial_weights(impact_scores, spatial_scores, stylistic_scores, categories, top_stylistic=30, top_mixed=15):
    """
    Create weights that prioritize stylistic dimensions and penalize spatial ones
    
    Args:
        impact_scores: Dictionary of dimension -> impact score
        spatial_scores: Dictionary of dimension -> spatial score  
        stylistic_scores: Dictionary of dimension -> stylistic score
        categories: Dictionary of dimension -> category ('spatial', 'stylistic', 'mixed')
        top_stylistic: Number of top stylistic dimensions to prioritize
        top_mixed: Number of top mixed dimensions to include
        
    Returns:
        weights: Array of anti-spatial weights for each dimension
    """
    weights = np.zeros(512)
    
    # Get stylistic dimensions sorted by impact
    stylistic_dims = [(dim, impact_scores[dim]) for dim, cat in categories.items() if cat == "stylistic"]
    stylistic_dims.sort(key=lambda x: x[1], reverse=True)
    
    # Get mixed dimensions that favor stylistic over spatial
    mixed_dims = [(dim, impact_scores[dim]) for dim, cat in categories.items() 
                  if cat == "mixed" and stylistic_scores[dim] > spatial_scores[dim]]
    mixed_dims.sort(key=lambda x: x[1], reverse=True)
    
    # Assign high weights to top stylistic dimensions
    for i, (dim, score) in enumerate(stylistic_dims[:top_stylistic]):
        weight = np.exp(-i / 8) * 3.0  # Strong boost for stylistic dimensions
        weights[dim] = weight
    
    # Assign moderate weights to good mixed dimensions  
    for i, (dim, score) in enumerate(mixed_dims[:top_mixed]):
        weight = np.exp(-i / 10) * 1.5  # Moderate boost for good mixed dimensions
        weights[dim] = weight
    
    # Assign very low weights to spatial dimensions (don't zero them completely)
    spatial_dims = [dim for dim, cat in categories.items() if cat == "spatial"]
    for dim in spatial_dims:
        weights[dim] = 0.05  # Very low but not zero
    
    # Normalize weights
    weights = weights / np.sum(weights) * (top_stylistic + top_mixed)
    
    print(f"Anti-spatial weights created:")
    print(f"  {len(stylistic_dims)} stylistic dimensions prioritized")
    print(f"  {len(mixed_dims)} mixed dimensions included") 
    print(f"  {len(spatial_dims)} spatial dimensions suppressed")
    
    return weights

if __name__ == "__main__":
    # Configuration
    NETWORK_PATH = "./checkpoints/scifi.pkl"
    OUTPUT_DIR = "./latent_analysis"
    
    # For quick testing, analyze only a sample of dimensions
    # Set to None to analyze all 512 dimensions (takes much longer)
    SAMPLE_DIMS = list(range(0, 512, 10))  # Every 10th dimension for quick test
    # SAMPLE_DIMS = None  # Uncomment this to analyze all dimensions
    
    # Initialize analyzer
    try:
        analyzer = LatentAnalyzer(NETWORK_PATH)
        
        print("Starting enhanced latent space analysis...")
        print("This will identify spatial vs stylistic dimensions...")
        print(f"Analysis will be saved to: {OUTPUT_DIR}")
        
        # Run enhanced analysis
        impact_scores, spatial_scores, stylistic_scores, categories = analyzer.analyze_all_dimensions(
            output_dir=OUTPUT_DIR,
            sample_dims=SAMPLE_DIMS
        )
        
        # Create original audio mapping weights
        print("\nCreating standard audio mapping weights...")
        standard_weights = create_audio_mapping_weights(impact_scores, top_n=50)
        standard_weights_path = os.path.join(OUTPUT_DIR, "audio_mapping_weights.npy")
        np.save(standard_weights_path, standard_weights)
        
        # Create anti-spatial weights (this is what you want!)
        print("\nCreating ANTI-SPATIAL audio mapping weights...")
        anti_spatial_weights = create_anti_spatial_weights(
            impact_scores, spatial_scores, stylistic_scores, categories,
            top_stylistic=30, top_mixed=15
        )
        anti_spatial_weights_path = os.path.join(OUTPUT_DIR, "anti_spatial_weights.npy")
        np.save(anti_spatial_weights_path, anti_spatial_weights)
        
        print(f"\n✅ Analysis complete!")
        print(f"Standard weights saved to: {standard_weights_path}")
        print(f"🎨 ANTI-SPATIAL weights saved to: {anti_spatial_weights_path}")
        print(f"\nTo use anti-spatial weights in your audio processor:")
        print(f"1. The audio processor will automatically detect and load them")
        print(f"2. Or manually copy {anti_spatial_weights_path}")
        print(f"   to: ./latent_analysis/audio_mapping_weights.npy")
        print(f"\nYour audio should now create more stylistic changes and less movement!")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have the correct network path and sufficient GPU memory.")