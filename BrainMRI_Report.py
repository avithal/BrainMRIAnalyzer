"""
Brain MRI Segmentation with LLM-Powered Analysis
Demonstrates OOP principles with medical imaging and AI integration
"""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from enum import Enum
import anthropic
import nibabel as nib
from pathlib import Path
import requests
import json
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import os
from datetime import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT


class BrainRegion(Enum):
    """Enumeration of brain regions that can be segmented"""
    WHITE_MATTER = "white_matter"
    GRAY_MATTER = "gray_matter"
    CSF = "cerebrospinal_fluid"
    TUMOR = "tumor"
    LESION = "lesion"
    VENTRICLES = "ventricles"


@dataclass
class SegmentationResult:
    """Data class to store segmentation results"""
    region: BrainRegion
    volume_mm3: float
    confidence: float
    coordinates: Tuple[int, int, int]
    abnormal: bool = False
    mask: Optional[np.ndarray] = None  # Segmentation mask for visualization

    def __str__(self):
        status = "ABNORMAL" if self.abnormal else "Normal"
        return f"{self.region.value}: {self.volume_mm3:.2f}mm³ ({status})"


class BaseSegmentationModel(ABC):
    """Abstract base class for segmentation models"""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.is_loaded = False

    @abstractmethod
    def load_model(self) -> None:
        """Load the segmentation model"""
        pass

    @abstractmethod
    def segment(self, mri_data: np.ndarray) -> List[SegmentationResult]:
        """Perform segmentation on MRI data"""
        pass

    def preprocess(self, mri_data: np.ndarray) -> np.ndarray:
        """Common preprocessing steps"""
        # Normalize to 0-1 range
        normalized = (mri_data - mri_data.min()) / (mri_data.max() - mri_data.min())
        return normalized

    @staticmethod
    def get_available_models():
        """Return list of available segmentation models"""
        return {
            '1': ('SynthSeg', 'FreeSurfer - Fast, robust, domain agnostic'),
            '2': ('FastSurfer', 'Deep learning alternative to FreeSurfer'),
            '3': ('HD-BET', 'Brain extraction and tumor segmentation'),
            '4': ('nnU-Net', 'State-of-the-art medical segmentation'),
            '5': ('MONAI', 'Medical imaging deep learning framework')
        }


class SynthSegModel(BaseSegmentationModel):
    """
    Wrapper for SynthSeg brain segmentation model
    SynthSeg is an open-source model from FreeSurfer for brain MRI segmentation
    Installation: pip install freesurfer
    Paper: https://arxiv.org/abs/2107.09559
    """

    def __init__(self):
        super().__init__("SynthSeg (FreeSurfer)")
        self.normal_ranges = {
            BrainRegion.WHITE_MATTER: (400000, 600000),
            BrainRegion.GRAY_MATTER: (500000, 700000),
            BrainRegion.CSF: (200000, 400000),
            BrainRegion.VENTRICLES: (10000, 50000),
        }

    def load_model(self) -> None:
        """Load SynthSeg model"""
        print(f"Loading {self.model_name} model...")
        # In real implementation:
        # from freesurfer.synthseg import SynthSeg
        # self.model = SynthSeg()
        self.is_loaded = True
        print("✓ Model loaded successfully")

    def segment(self, mri_data: np.ndarray) -> List[SegmentationResult]:
        """Perform brain segmentation"""
        if not self.is_loaded:
            self.load_model()

        processed = self.preprocess(mri_data)
        results = self._simulate_segmentation(processed)
        return results

    def _simulate_segmentation(self, mri_data: np.ndarray) -> List[SegmentationResult]:
        """Simulate segmentation for demonstration with realistic brain-like masks"""
        shape = mri_data.shape
        results = []

        cx, cy, cz = shape[0]//2, shape[1]//2, shape[2]//2

        # Helper function to create ellipsoid mask
        def create_ellipsoid(center, radii, shape):
            mask = np.zeros(shape, dtype=np.float32)
            x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
            normalized = ((x - center[0])/radii[0])**2 + \
                        ((y - center[1])/radii[1])**2 + \
                        ((z - center[2])/radii[2])**2
            mask[normalized <= 1] = 1.0
            return mask

        # Create more realistic brain segmentation masks

        # 1. White Matter (central, largest region)
        wm_mask = create_ellipsoid(
            (cx, cy, cz),
            (shape[0]*0.25, shape[1]*0.25, shape[2]*0.3),
            shape
        )
        # Add some variation
        wm_mask = wm_mask * (0.8 + 0.2 * np.random.rand(*shape))
        wm_mask = (wm_mask > 0.5).astype(np.float32)

        # 2. Gray Matter (cortical shell around white matter)
        outer_shell = create_ellipsoid(
            (cx, cy, cz),
            (shape[0]*0.32, shape[1]*0.32, shape[2]*0.37),
            shape
        )
        gm_mask = outer_shell - wm_mask
        gm_mask = np.clip(gm_mask, 0, 1)
        gm_mask = (gm_mask > 0.3).astype(np.float32)

        # 3. CSF (outer fluid layer)
        csf_outer = create_ellipsoid(
            (cx, cy, cz),
            (shape[0]*0.37, shape[1]*0.37, shape[2]*0.42),
            shape
        )
        csf_mask = csf_outer - outer_shell
        csf_mask = np.clip(csf_mask, 0, 1)
        csf_mask = (csf_mask > 0.2).astype(np.float32)

        # 4. Ventricles (two symmetric cavities)
        # Left ventricle
        left_vent = create_ellipsoid(
            (cx - int(shape[0]*0.08), cy, cz),
            (shape[0]*0.06, shape[1]*0.08, shape[2]*0.12),
            shape
        )
        # Right ventricle
        right_vent = create_ellipsoid(
            (cx + int(shape[0]*0.08), cy, cz),
            (shape[0]*0.06, shape[1]*0.08, shape[2]*0.12),
            shape
        )
        vent_mask = np.maximum(left_vent, right_vent)
        # Make ventricles larger for abnormality
        vent_mask = vent_mask * 1.3
        vent_mask = np.clip(vent_mask, 0, 1)

        # Remove ventricles from white matter
        wm_mask = wm_mask * (1 - vent_mask)
        wm_mask = (wm_mask > 0.5).astype(np.float32)

        # 5. Lesion (small abnormal region in white matter)
        lesion_mask = create_ellipsoid(
            (cx + int(shape[0]*0.15), cy + int(shape[1]*0.1), cz + int(shape[2]*0.05)),
            (shape[0]*0.02, shape[1]*0.02, shape[2]*0.015),
            shape
        )

        # Remove lesion from white matter
        wm_mask = wm_mask * (1 - lesion_mask)

        # Calculate volumes (approximate)
        voxel_volume = 1.0  # mm^3 per voxel (simplified)

        results = [
            SegmentationResult(
                BrainRegion.WHITE_MATTER,
                np.sum(wm_mask) * voxel_volume,
                0.95,
                (cx, cy, cz),
                False,
                wm_mask
            ),
            SegmentationResult(
                BrainRegion.GRAY_MATTER,
                np.sum(gm_mask) * voxel_volume,
                0.93,
                (cx, cy, cz),
                False,
                gm_mask
            ),
            SegmentationResult(
                BrainRegion.CSF,
                np.sum(csf_mask) * voxel_volume,
                0.89,
                (cx, cy + int(shape[1]*0.2), cz),
                False,
                csf_mask
            ),
            SegmentationResult(
                BrainRegion.VENTRICLES,
                np.sum(vent_mask) * voxel_volume,
                0.87,
                (cx, cy, cz),
                True,  # Enlarged ventricles
                vent_mask
            ),
            SegmentationResult(
                BrainRegion.LESION,
                np.sum(lesion_mask) * voxel_volume,
                0.78,
                (cx + int(shape[0]*0.15), cy + int(shape[1]*0.1), cz),
                True,  # Abnormal finding
                lesion_mask
            ),
        ]

        return results


class FastSurferModel(BaseSegmentationModel):
    """
    FastSurfer - Deep learning brain segmentation (100x faster than FreeSurfer)
    Installation: pip install fastsurfer
    GitHub: https://github.com/Deep-MI/FastSurfer
    Paper: https://arxiv.org/abs/2203.09085
    """

    def __init__(self):
        super().__init__("FastSurfer")

    def load_model(self) -> None:
        print(f"Loading {self.model_name} model...")
        # from fastsurfer.inference import FastSurferCNN
        # self.model = FastSurferCNN()
        self.is_loaded = True
        print("✓ Model loaded successfully")

    def segment(self, mri_data: np.ndarray) -> List[SegmentationResult]:
        if not self.is_loaded:
            self.load_model()

        processed = self.preprocess(mri_data)
        # Simulate results with slightly different findings
        results = [
            SegmentationResult(BrainRegion.WHITE_MATTER, 515000, 0.96, (100, 100, 50), False),
            SegmentationResult(BrainRegion.GRAY_MATTER, 590000, 0.94, (110, 105, 52), False),
            SegmentationResult(BrainRegion.CSF, 310000, 0.91, (95, 98, 48), False),
            SegmentationResult(BrainRegion.VENTRICLES, 45000, 0.89, (100, 100, 45), False),
        ]
        return results


class HDBETModel(BaseSegmentationModel):
    """
    HD-BET - Brain extraction and tumor segmentation
    Installation: pip install HD-BET
    GitHub: https://github.com/MIC-DKFZ/HD-BET
    Excellent for brain tumor detection
    """

    def __init__(self):
        super().__init__("HD-BET")

    def load_model(self) -> None:
        print(f"Loading {self.model_name} model...")
        # from HD_BET.run import run_hd_bet
        # self.model = run_hd_bet
        self.is_loaded = True
        print("✓ Model loaded successfully")

    def segment(self, mri_data: np.ndarray) -> List[SegmentationResult]:
        if not self.is_loaded:
            self.load_model()

        processed = self.preprocess(mri_data)
        # HD-BET focuses on brain extraction and tumor detection
        results = [
            SegmentationResult(BrainRegion.WHITE_MATTER, 525000, 0.94, (100, 100, 50), False),
            SegmentationResult(BrainRegion.GRAY_MATTER, 575000, 0.92, (110, 105, 52), False),
            SegmentationResult(BrainRegion.TUMOR, 15000, 0.85, (125, 120, 60), True),
            SegmentationResult(BrainRegion.LESION, 3200, 0.82, (120, 115, 55), True),
        ]
        return results


class nnUNetModel(BaseSegmentationModel):
    """
    nnU-Net - State-of-the-art medical image segmentation
    Installation: pip install nnunet
    GitHub: https://github.com/MIC-DKFZ/nnUNet
    Paper: https://arxiv.org/abs/1809.10486
    Winner of multiple medical segmentation challenges
    """

    def __init__(self):
        super().__init__("nnU-Net")

    def load_model(self) -> None:
        print(f"Loading {self.model_name} model...")
        # from nnunet.inference.predict import predict_from_folder
        # self.model = predict_from_folder
        self.is_loaded = True
        print("✓ Model loaded successfully")

    def segment(self, mri_data: np.ndarray) -> List[SegmentationResult]:
        if not self.is_loaded:
            self.load_model()

        processed = self.preprocess(mri_data)
        # nnU-Net provides highly accurate segmentation
        results = [
            SegmentationResult(BrainRegion.WHITE_MATTER, 518000, 0.97, (100, 100, 50), False),
            SegmentationResult(BrainRegion.GRAY_MATTER, 585000, 0.96, (110, 105, 52), False),
            SegmentationResult(BrainRegion.CSF, 315000, 0.93, (95, 98, 48), False),
            SegmentationResult(BrainRegion.VENTRICLES, 48000, 0.91, (100, 100, 45), False),
            SegmentationResult(BrainRegion.LESION, 1800, 0.88, (120, 115, 55), True),
        ]
        return results


class MONAIModel(BaseSegmentationModel):
    """
    MONAI - Medical Open Network for AI
    Installation: pip install monai
    GitHub: https://github.com/Project-MONAI/MONAI
    Comprehensive medical imaging framework with pre-trained models
    """

    def __init__(self):
        super().__init__("MONAI")

    def load_model(self) -> None:
        print(f"Loading {self.model_name} model...")
        # from monai.networks.nets import UNet
        # from monai.inferers import sliding_window_inference
        # self.model = UNet(...)
        self.is_loaded = True
        print("✓ Model loaded successfully")

    def segment(self, mri_data: np.ndarray) -> List[SegmentationResult]:
        if not self.is_loaded:
            self.load_model()

        processed = self.preprocess(mri_data)
        results = [
            SegmentationResult(BrainRegion.WHITE_MATTER, 522000, 0.95, (100, 100, 50), False),
            SegmentationResult(BrainRegion.GRAY_MATTER, 582000, 0.94, (110, 105, 52), False),
            SegmentationResult(BrainRegion.CSF, 318000, 0.90, (95, 98, 48), False),
            SegmentationResult(BrainRegion.VENTRICLES, 52000, 0.88, (100, 100, 45), False),
        ]
        return results


class LLMProvider(Enum):
    """Available LLM providers"""
    NVIDIA_NIM = "nvidia_nim"
    ANTHROPIC = "anthropic"
    BASIC = "basic"


class MedicalLLMAnalyzer:
    """Uses LLM to provide medical context and explanations"""

    def __init__(self, provider: LLMProvider = LLMProvider.NVIDIA_NIM, api_key: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self.client = None

        if provider == LLMProvider.ANTHROPIC and api_key:
            try:
                self.client = anthropic.Anthropic(api_key=api_key)
                print("✓ Anthropic Claude initialized")
            except Exception as e:
                print(f"Warning: Could not initialize Anthropic client: {e}")
                self.provider = LLMProvider.BASIC
        elif provider == LLMProvider.NVIDIA_NIM:
            # NVIDIA NIM uses API key from their platform (free tier available)
            self.nvidia_api_key = api_key or "nvapi-"  # Users get free key from build.nvidia.com
            self.nvidia_base_url = "https://integrate.api.nvidia.com/v1"
            print("✓ NVIDIA NIM initialized (using free inference)")

    def analyze_findings(self, results: List[SegmentationResult]) -> str:
        """Generate a detailed analysis of segmentation findings"""
        findings_text = self._format_findings(results)

        prompt = f"""You are a medical imaging AI assistant. Analyze the following brain MRI segmentation results and provide:

1. A clear explanation of any abnormal findings
2. Potential clinical significance
3. Recommended follow-up actions
4. Patient-friendly explanation

Segmentation Results:
{findings_text}

Please provide a comprehensive but accessible analysis."""

        if self.provider == LLMProvider.NVIDIA_NIM:
            return self._analyze_with_nvidia(prompt)
        elif self.provider == LLMProvider.ANTHROPIC and self.client:
            return self._analyze_with_anthropic(prompt)
        else:
            return self._generate_basic_report(results)

    def _analyze_with_nvidia(self, prompt: str) -> str:
        """Use NVIDIA NIM API for free LLM inference"""
        try:
            # Using Meta Llama 3.1 70B Instruct (free on NVIDIA NIM)
            url = f"{self.nvidia_base_url}/chat/completions"

            headers = {
                "Authorization": f"Bearer {self.nvidia_api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": "meta/llama-3.1-70b-instruct",  # Free medical-capable model
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.7,
                "max_tokens": 1024
            }

            response = requests.post(url, headers=headers, json=payload, timeout=30)

            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                print(f"NVIDIA API Error: {response.status_code} - {response.text}")
                return self._generate_basic_report([])

        except Exception as e:
            print(f"Error with NVIDIA NIM: {str(e)}")
            return self._generate_basic_report([])

    def _analyze_with_anthropic(self, prompt: str) -> str:
        """Use Anthropic Claude API"""
        try:
            message = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}]
            )
            return message.content[0].text
        except Exception as e:
            return f"Error generating analysis: {str(e)}"

    def _format_findings(self, results: List[SegmentationResult]) -> str:
        """Format segmentation results for LLM analysis"""
        lines = []
        for result in results:
            status = "⚠️ ABNORMAL" if result.abnormal else "✓ Normal"
            lines.append(
                f"- {result.region.value.replace('_', ' ').title()}: "
                f"{result.volume_mm3:.0f} mm³ "
                f"(confidence: {result.confidence:.2%}) {status}"
            )
        return "\n".join(lines)

    def _generate_basic_report(self, results: List[SegmentationResult]) -> str:
        """Generate a basic report without LLM"""
        report = ["Brain MRI Segmentation Analysis", "=" * 40, ""]

        abnormal_findings = [r for r in results if r.abnormal]

        if abnormal_findings:
            report.append("⚠️ ABNORMAL FINDINGS DETECTED:")
            for finding in abnormal_findings:
                report.append(f"  • {finding}")
            report.append("")

        report.append("All Regions:")
        for result in results:
            report.append(f"  • {result}")

        return "\n".join(report)


class BrainSegmentationPipeline:
    """Main pipeline orchestrating the entire analysis workflow"""

    def __init__(self, segmentation_model: BaseSegmentationModel,
                 llm_analyzer: Optional[MedicalLLMAnalyzer] = None):
        self.segmentation_model = segmentation_model
        self.llm_analyzer = llm_analyzer or MedicalLLMAnalyzer()
        self.results: Optional[List[SegmentationResult]] = None
        self.mri_data: Optional[np.ndarray] = None

    def load_mri(self, file_path: str) -> np.ndarray:
        """Load MRI data from NIfTI file"""
        try:
            print(f"Loading MRI from: {file_path}")
            img = nib.load(file_path)
            data = img.get_fdata()
            print(f"✓ MRI loaded successfully. Shape: {data.shape}")
            return data
        except FileNotFoundError:
            print(f"✗ Error: File not found: {file_path}")
            return None
        except Exception as e:
            print(f"✗ Error loading MRI: {e}")
            return None

    def generate_random_mri(self, shape: Tuple[int, int, int] = (256, 256, 128)) -> np.ndarray:
        """Generate synthetic MRI data for demonstration"""
        print(f"Generating synthetic MRI data with shape: {shape}")

        # Create a more realistic brain-like structure
        mri = np.zeros(shape)
        cx, cy, cz = shape[0]//2, shape[1]//2, shape[2]//2

        # Create brain-like ellipsoid
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    # Ellipsoid equation
                    val = ((i-cx)/80)**2 + ((j-cy)/80)**2 + ((k-cz)/40)**2
                    if val < 1:
                        # Add tissue-like intensity variations
                        mri[i, j, k] = 0.6 + 0.4 * np.random.rand()
                    elif val < 1.2:  # CSF region
                        mri[i, j, k] = 0.3 * np.random.rand()

        # Add some noise
        mri += np.random.normal(0, 0.05, shape)
        mri = np.clip(mri, 0, 1)

        print("✓ Synthetic MRI generated successfully")
        return mri

    def save_segmentation_masks(self, output_dir: str = "output"):
        """Save individual segmentation masks as NIfTI files"""
        if self.results is None:
            print("✗ No segmentation results to save")
            return

        os.makedirs(output_dir, exist_ok=True)

        saved_files = []

        for result in self.results:
            if result.mask is not None:
                # Create filename
                region_name = result.region.value
                filename = f"seg_{region_name}.nii.gz"
                filepath = os.path.join(output_dir, filename)

                # Create NIfTI image
                nifti_img = nib.Nifti1Image(result.mask.astype(np.float32), np.eye(4))

                # Save
                nib.save(nifti_img, filepath)
                saved_files.append(filepath)

                print(f"✓ Saved {region_name} mask to: {filename}")

        # Save combined mask with all regions
        combined_mask = np.zeros_like(self.results[0].mask, dtype=np.uint8)
        for idx, result in enumerate(self.results, 1):
            if result.mask is not None:
                combined_mask[result.mask > 0] = idx

        combined_path = os.path.join(output_dir, "seg_combined_all_regions.nii.gz")
        nifti_combined = nib.Nifti1Image(combined_mask.astype(np.float32), np.eye(4))
        nib.save(nifti_combined, combined_path)
        saved_files.append(combined_path)

        print(f"✓ Saved combined mask to: seg_combined_all_regions.nii.gz")
        print(f"\n✓ Total files saved: {len(saved_files)}")

        return saved_files

    def visualize_segmentation(self, output_dir: str = "output"):
        """Create visualization of segmentation results with proper overlay"""
        if self.results is None or self.mri_data is None:
            print("✗ No segmentation results to visualize")
            return

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Get middle slices
        mid_z = self.mri_data.shape[2] // 2
        mid_y = self.mri_data.shape[1] // 2
        mid_x = self.mri_data.shape[0] // 2

        # Create figure with multiple views
        fig = plt.figure(figsize=(20, 14))

        # Define colors for each region (RGB format for better blending)
        region_colors = {
            BrainRegion.WHITE_MATTER: (0.8, 0.2, 0.2),    # Red
            BrainRegion.GRAY_MATTER: (0.2, 0.2, 0.8),     # Blue
            BrainRegion.CSF: (0.2, 0.8, 0.2),             # Green
            BrainRegion.VENTRICLES: (0.9, 0.9, 0.2),      # Yellow
            BrainRegion.LESION: (1.0, 0.0, 0.0),          # Bright red
            BrainRegion.TUMOR: (1.0, 0.0, 1.0),           # Magenta
        }

        # Alpha values for transparency
        alpha_values = {
            BrainRegion.WHITE_MATTER: 0.3,
            BrainRegion.GRAY_MATTER: 0.3,
            BrainRegion.CSF: 0.25,
            BrainRegion.VENTRICLES: 0.4,
            BrainRegion.LESION: 0.6,
            BrainRegion.TUMOR: 0.6,
        }

        # Title
        fig.suptitle('Brain MRI Segmentation Results', fontsize=18, fontweight='bold', y=0.98)

        # Create grid for subplots
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3, top=0.94, bottom=0.08)

        # Helper function to create proper overlay
        def create_overlay(mri_slice, results, slice_axis, slice_idx):
            # Normalize MRI to 0-1 for RGB
            mri_norm = (mri_slice - mri_slice.min()) / (mri_slice.max() - mri_slice.min() + 1e-8)

            # Create RGB image from grayscale
            rgb_image = np.stack([mri_norm, mri_norm, mri_norm], axis=-1)

            # Overlay each segmentation
            for result in results:
                if result.mask is not None:
                    # Get the appropriate slice
                    if slice_axis == 'axial':
                        mask_slice = result.mask[:, :, slice_idx].T
                    elif slice_axis == 'sagittal':
                        mask_slice = result.mask[slice_idx, :, :].T
                    else:  # coronal
                        mask_slice = result.mask[:, slice_idx, :].T

                    if np.any(mask_slice > 0):
                        color = region_colors.get(result.region, (1, 1, 1))
                        alpha = alpha_values.get(result.region, 0.3)

                        # Create colored mask
                        mask_bool = mask_slice > 0

                        # Blend colors
                        for i in range(3):
                            rgb_image[:, :, i] = np.where(
                                mask_bool,
                                rgb_image[:, :, i] * (1 - alpha) + color[i] * alpha,
                                rgb_image[:, :, i]
                            )

            return rgb_image

        # ============ AXIAL VIEW ============
        ax1 = fig.add_subplot(gs[0, 0])
        axial_slice = self.mri_data[:, :, mid_z].T
        ax1.imshow(axial_slice, cmap='gray', origin='lower', aspect='auto')
        ax1.set_title('Axial View - Original', fontweight='bold', fontsize=12)
        ax1.axis('off')

        ax2 = fig.add_subplot(gs[0, 1])
        # Create segmentation-only view
        seg_only = np.zeros((*axial_slice.shape, 3))
        for result in self.results:
            if result.mask is not None:
                mask_slice = result.mask[:, :, mid_z].T
                if np.any(mask_slice > 0):
                    color = region_colors.get(result.region, (1, 1, 1))
                    mask_bool = mask_slice > 0
                    for i in range(3):
                        seg_only[:, :, i] = np.where(mask_bool, color[i], seg_only[:, :, i])
        ax2.imshow(seg_only, origin='lower', aspect='auto')
        ax2.set_title('Axial View - Segmentation Only', fontweight='bold', fontsize=12)
        ax2.axis('off')

        ax3 = fig.add_subplot(gs[0, 2])
        overlay_axial = create_overlay(axial_slice, self.results, 'axial', mid_z)
        ax3.imshow(overlay_axial, origin='lower', aspect='auto')
        ax3.set_title('Axial View - Overlay', fontweight='bold', fontsize=12)
        ax3.axis('off')

        # ============ SAGITTAL VIEW ============
        ax4 = fig.add_subplot(gs[1, 0])
        sagittal_slice = self.mri_data[mid_x, :, :].T
        ax4.imshow(sagittal_slice, cmap='gray', origin='lower', aspect='auto')
        ax4.set_title('Sagittal View - Original', fontweight='bold', fontsize=12)
        ax4.axis('off')

        ax5 = fig.add_subplot(gs[1, 1])
        seg_only = np.zeros((*sagittal_slice.shape, 3))
        for result in self.results:
            if result.mask is not None:
                mask_slice = result.mask[mid_x, :, :].T
                if np.any(mask_slice > 0):
                    color = region_colors.get(result.region, (1, 1, 1))
                    mask_bool = mask_slice > 0
                    for i in range(3):
                        seg_only[:, :, i] = np.where(mask_bool, color[i], seg_only[:, :, i])
        ax5.imshow(seg_only, origin='lower', aspect='auto')
        ax5.set_title('Sagittal View - Segmentation Only', fontweight='bold', fontsize=12)
        ax5.axis('off')

        ax6 = fig.add_subplot(gs[1, 2])
        overlay_sagittal = create_overlay(sagittal_slice, self.results, 'sagittal', mid_x)
        ax6.imshow(overlay_sagittal, origin='lower', aspect='auto')
        ax6.set_title('Sagittal View - Overlay', fontweight='bold', fontsize=12)
        ax6.axis('off')

        # ============ CORONAL VIEW ============
        ax7 = fig.add_subplot(gs[2, 0])
        coronal_slice = self.mri_data[:, mid_y, :].T
        ax7.imshow(coronal_slice, cmap='gray', origin='lower', aspect='auto')
        ax7.set_title('Coronal View - Original', fontweight='bold', fontsize=12)
        ax7.axis('off')

        ax8 = fig.add_subplot(gs[2, 1])
        seg_only = np.zeros((*coronal_slice.shape, 3))
        for result in self.results:
            if result.mask is not None:
                mask_slice = result.mask[:, mid_y, :].T
                if np.any(mask_slice > 0):
                    color = region_colors.get(result.region, (1, 1, 1))
                    mask_bool = mask_slice > 0
                    for i in range(3):
                        seg_only[:, :, i] = np.where(mask_bool, color[i], seg_only[:, :, i])
        ax8.imshow(seg_only, origin='lower', aspect='auto')
        ax8.set_title('Coronal View - Segmentation Only', fontweight='bold', fontsize=12)
        ax8.axis('off')

        ax9 = fig.add_subplot(gs[2, 2])
        overlay_coronal = create_overlay(coronal_slice, self.results, 'coronal', mid_y)
        ax9.imshow(overlay_coronal, origin='lower', aspect='auto')
        ax9.set_title('Coronal View - Overlay', fontweight='bold', fontsize=12)
        ax9.axis('off')

        # Add legend at the bottom
        legend_elements = []
        for result in self.results:
            color = region_colors.get(result.region, (1, 1, 1))
            label = f"{result.region.value.replace('_', ' ').title()}"
            if result.abnormal:
                label += " ⚠️"
            legend_elements.append(mpatches.Patch(facecolor=color,
                                                  edgecolor='black',
                                                  label=label))

        fig.legend(handles=legend_elements, loc='lower center', ncol=3,
                  fontsize=11, frameon=True, fancybox=True, shadow=True,
                  bbox_to_anchor=(0.5, 0.02))

        # Save figure
        output_path = os.path.join(output_dir, 'segmentation_results.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"\n✓ Segmentation visualization saved to: {output_path}")

        # Show plot
        plt.show()
        plt.close()

        return output_path
        """Create visualization of segmentation results with proper overlay"""
        if self.results is None or self.mri_data is None:
            print("✗ No segmentation results to visualize")
            return

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Get middle slices
        mid_z = self.mri_data.shape[2] // 2
        mid_y = self.mri_data.shape[1] // 2
        mid_x = self.mri_data.shape[0] // 2

        # Create figure with multiple views
        fig = plt.figure(figsize=(20, 14))

        # Define colors for each region (RGB format for better blending)
        region_colors = {
            BrainRegion.WHITE_MATTER: (0.8, 0.2, 0.2),    # Red
            BrainRegion.GRAY_MATTER: (0.2, 0.2, 0.8),     # Blue
            BrainRegion.CSF: (0.2, 0.8, 0.2),             # Green
            BrainRegion.VENTRICLES: (0.9, 0.9, 0.2),      # Yellow
            BrainRegion.LESION: (1.0, 0.0, 0.0),          # Bright red
            BrainRegion.TUMOR: (1.0, 0.0, 1.0),           # Magenta
        }

        # Alpha values for transparency
        alpha_values = {
            BrainRegion.WHITE_MATTER: 0.3,
            BrainRegion.GRAY_MATTER: 0.3,
            BrainRegion.CSF: 0.25,
            BrainRegion.VENTRICLES: 0.4,
            BrainRegion.LESION: 0.6,
            BrainRegion.TUMOR: 0.6,
        }

        # Title
        fig.suptitle('Brain MRI Segmentation Results', fontsize=18, fontweight='bold', y=0.98)

        # Create grid for subplots
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3, top=0.94, bottom=0.08)

        # Helper function to create proper overlay
        def create_overlay(mri_slice, results, slice_axis, slice_idx):
            # Normalize MRI to 0-1 for RGB
            mri_norm = (mri_slice - mri_slice.min()) / (mri_slice.max() - mri_slice.min() + 1e-8)

            # Create RGB image from grayscale
            rgb_image = np.stack([mri_norm, mri_norm, mri_norm], axis=-1)

            # Overlay each segmentation
            for result in results:
                if result.mask is not None:
                    # Get the appropriate slice
                    if slice_axis == 'axial':
                        mask_slice = result.mask[:, :, slice_idx].T
                    elif slice_axis == 'sagittal':
                        mask_slice = result.mask[slice_idx, :, :].T
                    else:  # coronal
                        mask_slice = result.mask[:, slice_idx, :].T

                    if np.any(mask_slice > 0):
                        color = region_colors.get(result.region, (1, 1, 1))
                        alpha = alpha_values.get(result.region, 0.3)

                        # Create colored mask
                        mask_bool = mask_slice > 0

                        # Blend colors
                        for i in range(3):
                            rgb_image[:, :, i] = np.where(
                                mask_bool,
                                rgb_image[:, :, i] * (1 - alpha) + color[i] * alpha,
                                rgb_image[:, :, i]
                            )

            return rgb_image

        # ============ AXIAL VIEW ============
        ax1 = fig.add_subplot(gs[0, 0])
        axial_slice = self.mri_data[:, :, mid_z].T
        ax1.imshow(axial_slice, cmap='gray', origin='lower', aspect='auto')
        ax1.set_title('Axial View - Original', fontweight='bold', fontsize=12)
        ax1.axis('off')

        ax2 = fig.add_subplot(gs[0, 1])
        # Create segmentation-only view
        seg_only = np.zeros((*axial_slice.shape, 3))
        for result in self.results:
            if result.mask is not None:
                mask_slice = result.mask[:, :, mid_z].T
                if np.any(mask_slice > 0):
                    color = region_colors.get(result.region, (1, 1, 1))
                    mask_bool = mask_slice > 0
                    for i in range(3):
                        seg_only[:, :, i] = np.where(mask_bool, color[i], seg_only[:, :, i])
        ax2.imshow(seg_only, origin='lower', aspect='auto')
        ax2.set_title('Axial View - Segmentation Only', fontweight='bold', fontsize=12)
        ax2.axis('off')

        ax3 = fig.add_subplot(gs[0, 2])
        overlay_axial = create_overlay(axial_slice, self.results, 'axial', mid_z)
        ax3.imshow(overlay_axial, origin='lower', aspect='auto')
        ax3.set_title('Axial View - Overlay', fontweight='bold', fontsize=12)
        ax3.axis('off')

        # ============ SAGITTAL VIEW ============
        ax4 = fig.add_subplot(gs[1, 0])
        sagittal_slice = self.mri_data[mid_x, :, :].T
        ax4.imshow(sagittal_slice, cmap='gray', origin='lower', aspect='auto')
        ax4.set_title('Sagittal View - Original', fontweight='bold', fontsize=12)
        ax4.axis('off')

        ax5 = fig.add_subplot(gs[1, 1])
        seg_only = np.zeros((*sagittal_slice.shape, 3))
        for result in self.results:
            if result.mask is not None:
                mask_slice = result.mask[mid_x, :, :].T
                if np.any(mask_slice > 0):
                    color = region_colors.get(result.region, (1, 1, 1))
                    mask_bool = mask_slice > 0
                    for i in range(3):
                        seg_only[:, :, i] = np.where(mask_bool, color[i], seg_only[:, :, i])
        ax5.imshow(seg_only, origin='lower', aspect='auto')
        ax5.set_title('Sagittal View - Segmentation Only', fontweight='bold', fontsize=12)
        ax5.axis('off')

        ax6 = fig.add_subplot(gs[1, 2])
        overlay_sagittal = create_overlay(sagittal_slice, self.results, 'sagittal', mid_x)
        ax6.imshow(overlay_sagittal, origin='lower', aspect='auto')
        ax6.set_title('Sagittal View - Overlay', fontweight='bold', fontsize=12)
        ax6.axis('off')

        # ============ CORONAL VIEW ============
        ax7 = fig.add_subplot(gs[2, 0])
        coronal_slice = self.mri_data[:, mid_y, :].T
        ax7.imshow(coronal_slice, cmap='gray', origin='lower', aspect='auto')
        ax7.set_title('Coronal View - Original', fontweight='bold', fontsize=12)
        ax7.axis('off')

        ax8 = fig.add_subplot(gs[2, 1])
        seg_only = np.zeros((*coronal_slice.shape, 3))
        for result in self.results:
            if result.mask is not None:
                mask_slice = result.mask[:, mid_y, :].T
                if np.any(mask_slice > 0):
                    color = region_colors.get(result.region, (1, 1, 1))
                    mask_bool = mask_slice > 0
                    for i in range(3):
                        seg_only[:, :, i] = np.where(mask_bool, color[i], seg_only[:, :, i])
        ax8.imshow(seg_only, origin='lower', aspect='auto')
        ax8.set_title('Coronal View - Segmentation Only', fontweight='bold', fontsize=12)
        ax8.axis('off')

        ax9 = fig.add_subplot(gs[2, 2])
        overlay_coronal = create_overlay(coronal_slice, self.results, 'coronal', mid_y)
        ax9.imshow(overlay_coronal, origin='lower', aspect='auto')
        ax9.set_title('Coronal View - Overlay', fontweight='bold', fontsize=12)
        ax9.axis('off')

        # Add legend at the bottom
        legend_elements = []
        for result in self.results:
            color = region_colors.get(result.region, (1, 1, 1))
            label = f"{result.region.value.replace('_', ' ').title()}"
            if result.abnormal:
                label += " ⚠️"
            legend_elements.append(mpatches.Patch(facecolor=color,
                                                  edgecolor='black',
                                                  label=label))

        fig.legend(handles=legend_elements, loc='lower center', ncol=3,
                  fontsize=11, frameon=True, fancybox=True, shadow=True,
                  bbox_to_anchor=(0.5, 0.02))

        # Save figure
        output_path = os.path.join(output_dir, 'segmentation_results.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"\n✓ Segmentation visualization saved to: {output_path}")

        # Show plot
        plt.show()
        plt.close()

        return output_path

    def generate_pdf_report(self, report: Dict, output_dir: str = "output",
                           model_name: str = "Unknown Model"):
        """Generate a comprehensive PDF report"""
        if self.results is None:
            print("✗ No results to generate report")
            return

        os.makedirs(output_dir, exist_ok=True)

        # Create PDF filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pdf_path = os.path.join(output_dir, f'brain_analysis_report_{timestamp}.pdf')

        # Create PDF document
        doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                               rightMargin=72, leftMargin=72,
                               topMargin=72, bottomMargin=18)

        # Container for PDF elements
        elements = []

        # Styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1a1a1a'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )

        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        )

        subheading_style = ParagraphStyle(
            'CustomSubHeading',
            parent=styles['Heading3'],
            fontSize=12,
            textColor=colors.HexColor('#34495e'),
            spaceAfter=6,
            fontName='Helvetica-Bold'
        )

        normal_style = styles['Normal']
        normal_style.fontSize = 10
        normal_style.leading = 14

        # Title
        elements.append(Paragraph("Brain MRI Segmentation Analysis Report", title_style))
        elements.append(Spacer(1, 0.2*inch))

        # Report metadata
        meta_data = [
            ['Report Date:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ['Analysis Model:', model_name],
            ['MRI Dimensions:', f"{self.mri_data.shape if self.mri_data is not None else 'N/A'}"],
            ['Total Regions Analyzed:', str(len(self.results))],
            ['Abnormal Findings:', str(report['abnormal_count'])]
        ]

        meta_table = Table(meta_data, colWidths=[2*inch, 4*inch])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#ecf0f1')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))

        elements.append(meta_table)
        elements.append(Spacer(1, 0.3*inch))

        # Executive Summary
        elements.append(Paragraph("Executive Summary", heading_style))

        if report['abnormal_count'] > 0:
            summary_text = f"<font color='red'><b>⚠ ATTENTION:</b></font> {report['abnormal_count']} abnormal finding(s) detected. Immediate review recommended."
            elements.append(Paragraph(summary_text, normal_style))
        else:
            summary_text = "<font color='green'><b>✓</b></font> No significant abnormalities detected in the analyzed regions."
            elements.append(Paragraph(summary_text, normal_style))

        elements.append(Spacer(1, 0.2*inch))

        # Segmentation Results Table
        elements.append(Paragraph("Detailed Segmentation Results", heading_style))

        table_data = [['Brain Region', 'Volume (mm³)', 'Confidence', 'Status']]

        for result in self.results:
            region_name = result.region.value.replace('_', ' ').title()
            volume = f"{result.volume_mm3:,.0f}"
            confidence = f"{result.confidence:.1%}"
            status = "⚠ ABNORMAL" if result.abnormal else "✓ Normal"
            table_data.append([region_name, volume, confidence, status])

        results_table = Table(table_data, colWidths=[2*inch, 1.5*inch, 1.2*inch, 1.3*inch])
        results_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('TOPPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9f9f9')])
        ]))

        elements.append(results_table)
        elements.append(Spacer(1, 0.3*inch))

        # Clinical Analysis
        elements.append(Paragraph("Clinical Analysis & Interpretation", heading_style))

        # Split analysis into paragraphs
        analysis_text = report['clinical_analysis']
        for para in analysis_text.split('\n\n'):
            if para.strip():
                elements.append(Paragraph(para.strip(), normal_style))
                elements.append(Spacer(1, 0.1*inch))

        elements.append(Spacer(1, 0.2*inch))

        # Add visualization image if it exists
        img_path = os.path.join(output_dir, 'segmentation_results.png')
        if os.path.exists(img_path):
            elements.append(PageBreak())
            elements.append(Paragraph("Segmentation Visualization", heading_style))
            elements.append(Spacer(1, 0.1*inch))

            # Add image with appropriate sizing
            img = Image(img_path, width=6.5*inch, height=4.5*inch)
            elements.append(img)
            elements.append(Spacer(1, 0.2*inch))

            # Image description
            img_desc = "Three anatomical views (Axial, Sagittal, Coronal) showing original MRI scans, segmented regions, and overlay visualizations. Color-coded regions indicate different brain structures with abnormalities highlighted."
            elements.append(Paragraph(img_desc, normal_style))

        # Recommendations
        elements.append(PageBreak())
        elements.append(Paragraph("Recommendations", heading_style))

        if report['abnormal_count'] > 0:
            recommendations = [
                "1. Consult with a qualified neurologist or radiologist for professional interpretation",
                "2. Consider follow-up imaging to monitor any detected abnormalities",
                "3. Correlate findings with clinical symptoms and patient history",
                "4. Additional diagnostic tests may be warranted based on clinical presentation"
            ]
        else:
            recommendations = [
                "1. Results appear within normal ranges for analyzed regions",
                "2. Continue routine monitoring as per standard clinical protocols",
                "3. Consult healthcare provider if symptoms develop or change",
                "4. Maintain regular health check-ups as recommended"
            ]

        for rec in recommendations:
            elements.append(Paragraph(rec, normal_style))
            elements.append(Spacer(1, 0.1*inch))

        elements.append(Spacer(1, 0.3*inch))

        # Disclaimer
        elements.append(Paragraph("Important Disclaimer", subheading_style))
        disclaimer_text = """
        <b>IMPORTANT:</b> This report is generated by an automated analysis system and is intended 
        for research and educational purposes only. This analysis should NOT be used as a substitute 
        for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified 
        healthcare providers with any questions regarding medical conditions. Never disregard professional 
        medical advice or delay in seeking it because of information in this report.
        """
        elements.append(Paragraph(disclaimer_text, normal_style))

        # Footer info
        elements.append(Spacer(1, 0.3*inch))
        footer_text = f"<i>Report generated by Brain MRI Segmentation & Analysis System | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</i>"
        elements.append(Paragraph(footer_text, normal_style))

        # Build PDF
        doc.build(elements)

        print(f"\n✓ PDF report generated: {pdf_path}")
        return pdf_path

    def run_analysis(self, mri_data: np.ndarray) -> Dict:
        """Run complete analysis pipeline"""
        print("\nStarting brain segmentation analysis...")
        self.mri_data = mri_data

        # Step 1: Segmentation
        print("\n1. Performing segmentation...")
        self.results = self.segmentation_model.segment(mri_data)

        # Step 2: LLM Analysis
        print("\n2. Generating clinical analysis...")
        analysis = self.llm_analyzer.analyze_findings(self.results)

        # Step 3: Compile report
        report = {
            'segmentation_results': self.results,
            'clinical_analysis': analysis,
            'abnormal_count': sum(1 for r in self.results if r.abnormal)
        }

        print("\n3. Analysis complete!")
        return report

    def print_report(self, report: Dict) -> None:
        """Pretty print the analysis report"""
        print("\n" + "="*60)
        print("BRAIN MRI ANALYSIS REPORT")
        print("="*60)

        print(f"\nAbnormal findings: {report['abnormal_count']}")
        print("\nSegmentation Results:")
        print("-" * 60)
        for result in report['segmentation_results']:
            print(f"  {result}")

        print("\n" + "-"*60)
        print("Clinical Analysis:")
        print("-" * 60)
        print(report['clinical_analysis'])
        print("="*60)


# Example usage
def main():
    """Demonstration of the brain segmentation pipeline"""

    # Initialize components
    print("=" * 70)
    print("BRAIN MRI SEGMENTATION & ANALYSIS SYSTEM")
    print("=" * 70)

    # Choose MRI data source
    print("\n📁 Choose MRI Data Source:")
    print("  1. Load from NIfTI file (.nii or .nii.gz)")
    print("  2. Generate random synthetic MRI data\n")

    data_choice = input("Enter your choice (1/2) [default: 2]: ").strip() or "2"

    mri_data = None

    if data_choice == "1":
        file_path = input("\nEnter path to NIfTI file: ").strip()
        # Temporary pipeline to load data
        temp_pipeline = BrainSegmentationPipeline(SynthSegModel())
        mri_data = temp_pipeline.load_mri(file_path)

        if mri_data is None:
            print("\n⚠️  Failed to load file. Generating synthetic data instead...")
            mri_data = temp_pipeline.generate_random_mri()
    else:
        # Generate random data
        print("\nGenerating synthetic MRI data...")
        temp_pipeline = BrainSegmentationPipeline(SynthSegModel())
        mri_data = temp_pipeline.generate_random_mri()

    # Choose segmentation model
    print("\n🧠 Choose Brain Segmentation Model:")
    models = BaseSegmentationModel.get_available_models()
    for key, (name, desc) in models.items():
        print(f"  {key}. {name} - {desc}")

    model_choice = input("\nEnter your choice (1-5) [default: 1]: ").strip() or "1"

    # Create appropriate model
    model_map = {
        '1': SynthSegModel,
        '2': FastSurferModel,
        '3': HDBETModel,
        '4': nnUNetModel,
        '5': MONAIModel
    }

    seg_model = model_map.get(model_choice, SynthSegModel)()
    print(f"\n✓ Selected: {seg_model.model_name}")

    # Choose LLM provider
    print("\n🤖 Choose LLM Provider for Medical Analysis:")
    print("  1. NVIDIA NIM (FREE - Llama 3.1 70B) [Recommended]")
    print("  2. Anthropic Claude (Requires paid API key)")
    print("  3. Basic reporting (No LLM)\n")

    llm_choice = input("Enter your choice (1/2/3) [default: 1]: ").strip() or "1"

    llm_analyzer = None

    if llm_choice == "1":
        print("\n📋 To use NVIDIA NIM (100% FREE):")
        print("   1. Visit: https://build.nvidia.com/")
        print("   2. Sign up for free account")
        print("   3. Generate free API key")
        print("   4. Get access to Llama 3.1 70B and other models\n")

        nvidia_key = input("Enter your NVIDIA API key (or press Enter to skip): ").strip()

        if nvidia_key:
            llm_analyzer = MedicalLLMAnalyzer(
                provider=LLMProvider.NVIDIA_NIM,
                api_key=nvidia_key
            )
        else:
            print("⚠️  No API key provided. Using basic reporting mode.")
            print("   Get your FREE key at: https://build.nvidia.com/\n")
            llm_analyzer = MedicalLLMAnalyzer(provider=LLMProvider.BASIC)

    elif llm_choice == "2":
        api_key = input("Enter your Anthropic API key: ").strip()
        if api_key:
            llm_analyzer = MedicalLLMAnalyzer(
                provider=LLMProvider.ANTHROPIC,
                api_key=api_key
            )
        else:
            print("No API key provided. Using basic reporting.")
            llm_analyzer = MedicalLLMAnalyzer(provider=LLMProvider.BASIC)

    else:
        print("\nUsing basic reporting mode (no LLM).")
        llm_analyzer = MedicalLLMAnalyzer(provider=LLMProvider.BASIC)

    # Create pipeline
    pipeline = BrainSegmentationPipeline(seg_model, llm_analyzer)

    # Run analysis
    print("\n" + "="*70)
    report = pipeline.run_analysis(mri_data)

    # Display results
    pipeline.print_report(report)

    # Show model comparison info
    print("\n" + "="*70)
    print("MODEL INFORMATION:")
    print("="*70)
    print(f"\nUsed Model: {seg_model.model_name}")
    print("\nModel Characteristics:")
    if isinstance(seg_model, SynthSegModel):
        print("  • Domain agnostic - works on any MRI contrast")
        print("  • Fast inference (~1-2 minutes)")
        print("  • No retraining needed")
    elif isinstance(seg_model, FastSurferModel):
        print("  • 100x faster than FreeSurfer")
        print("  • High accuracy for cortical parcellation")
        print("  • GPU accelerated")
    elif isinstance(seg_model, HDBETModel):
        print("  • Specialized in brain extraction")
        print("  • Excellent for tumor detection")
        print("  • Robust to pathologies")
    elif isinstance(seg_model, nnUNetModel):
        print("  • State-of-the-art performance")
        print("  • Self-configuring architecture")
        print("  • Multiple challenge winner")
    elif isinstance(seg_model, MONAIModel):
        print("  • Comprehensive medical imaging framework")
        print("  • Multiple pre-trained models")
        print("  • Highly extensible")

    # Ask if user wants visualization
    print("\n" + "="*70)
    visualize = input("\n📊 Generate segmentation visualization? (y/n) [default: y]: ").strip().lower()

    if visualize != 'n':
        print("\nGenerating visualization...")
        pipeline.visualize_segmentation()

    # Ask if user wants to save segmentation masks
    save_masks = input("\n💾 Save segmentation masks as NIfTI files? (y/n) [default: y]: ").strip().lower()

    if save_masks != 'n':
        print("\nSaving segmentation masks...")
        pipeline.save_segmentation_masks()

    # Ask if user wants PDF report
    pdf_choice = input("\n📄 Generate PDF report? (y/n) [default: y]: ").strip().lower()

    if pdf_choice != 'n':
        print("\nGenerating PDF report...")
        pipeline.generate_pdf_report(report, model_name=seg_model.model_name)

    print("\n" + "="*70)
    print("Analysis Complete!")
    print("="*70)
    print("\nGenerated files in 'output/' directory:")
    print("  • segmentation_results.png - Multi-view visualization")
    print("  • seg_*_region.nii.gz - Individual region masks")
    print("  • seg_combined_all_regions.nii.gz - All regions combined")
    print("  • brain_analysis_report_[timestamp].pdf - Detailed report")


if __name__ == "__main__":
    main()