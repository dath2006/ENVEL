"""
Application configuration settings.
"""
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Dict, List


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # API Settings
    APP_NAME: str = "C&D Waste Classification API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Model Settings
    MODEL_CONFIDENCE_THRESHOLD: float = 0.55
    YOLO_MODEL: str = r"d:\ENVEL\SAM2-Adapter-CDW\model_CDW-Seg.pth"
    PIXELS_PER_CM: float = 10.0  # Calibration factor (pixels per cm)
    
    # Ensemble Mode: Combines SAM2 (class) + YOLO (detection) for piles
    USE_ENSEMBLE: bool = True  # Enabled for pile/bulk analysis
    
    # Post-processing Settings
    ENABLE_POSTPROCESSING: bool = True
    NMS_IOU_THRESHOLD: float = 0.45  # IoU threshold for Non-Maximum Suppression
    MIN_DETECTION_AREA_RATIO: float = 0.01  # Min 1% of image area (filters small/noise)
    MAX_DETECTION_AREA_RATIO: float = 1.0  # Max 100% - don't filter large masks
    MORPHOLOGY_KERNEL_SIZE: int = 5  # Kernel size for mask cleanup
    
    # File Settings
    UPLOAD_DIR: Path = Path("uploads")
    MAX_FILE_SIZE: int = 30 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS: List[str] = ["jpg", "jpeg", "png", "webp"]
    
    class Config:
        env_file = ".env"
        extra = "ignore"


# Waste material classes that we detect
WASTE_CLASSES: Dict[int, str] = {
    0: "brick",
    1: "concrete",
    2: "metal",
    3: "wood",
    4: "hard plastic",
    5: "soft plastic",
    6: "cardboard",
    7: "plaster board",
    8: "fabric",
    9: "fill dirt",
    10: "bin",
    11: "other"
}

# Grade definitions for each material type
GRADE_DEFINITIONS = {
    "brick": {
        "Grade A (First Class)": {
            "description": "Sharp edges, uniform color, no cracks",
            "action": "Direct Reuse",
            "criteria": ["edges_intact", "uniform_color", "no_cracks"],
            "color": "#22c55e"
        },
        "Grade B (Second Class)": {
            "description": "Slight unevenness, minor chips allowed",
            "action": "Reuse with Treatment",
            "criteria": ["minor_damage", "acceptable_color"],
            "color": "#eab308"
        },
        "Grade C (Third Class)": {
            "description": "Blunt edges, distorted shape, cracks present",
            "action": "Recycle as Aggregate",
            "criteria": ["major_damage", "distorted"],
            "color": "#ef4444"
        }
    },
    "concrete": {
        "Grade 1": {
            "description": "Large clean pieces (20-40mm potential)",
            "action": "Sub-base, Drainage, Foundations",
            "criteria": ["large_size", "clean"],
            "color": "#22c55e"
        },
        "Grade 2": {
            "description": "Medium pieces (10-20mm potential)",
            "action": "Driveways, Footpaths, Landscaping",
            "criteria": ["medium_size"],
            "color": "#eab308"
        },
        "Grade 3": {
            "description": "Small pieces/dust (<10mm)",
            "action": "Filling, Leveling, Pipe Bedding",
            "criteria": ["small_size", "crushed"],
            "color": "#ef4444"
        }
    },
    "metal": {
        "Grade A": {
            "description": "Clean, minimal rust, intact structure",
            "action": "Direct Reuse / High-value Recycling",
            "criteria": ["clean", "no_rust", "intact"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Moderate rust, minor deformation",
            "action": "Recycling after Treatment",
            "criteria": ["moderate_rust", "minor_damage"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Heavy rust, significant damage",
            "action": "Melt-down Recycling",
            "criteria": ["heavy_rust", "major_damage"],
            "color": "#ef4444"
        }
    },
    "wood": {
        "Grade A": {
            "description": "Clean, no rot, minimal defects",
            "action": "Direct Reuse",
            "criteria": ["clean", "no_rot", "straight"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Minor imperfections, some warping",
            "action": "Reuse with Modifications",
            "criteria": ["minor_defects", "usable"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Rot present, major cracks",
            "action": "Chip for Mulch/Fuel",
            "criteria": ["rot", "major_damage"],
            "color": "#ef4444"
        }
    },
    "hard plastic": {
        "Grade A": {
            "description": "Clean, identifiable rigid plastic",
            "action": "Direct Recycling (High Grade)",
            "criteria": ["clean", "rigid", "intact"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Surface dirt, minor cracks",
            "action": "Recycling after Cleaning",
            "criteria": ["dirty", "minor_damage"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Contaminated or degraded",
            "action": "Energy Recovery",
            "criteria": ["contaminated", "degraded"],
            "color": "#ef4444"
        }
    },
    "soft plastic": {
        "Grade A": {
            "description": "Clean film/wrap, no residue",
            "action": "Film Recycling",
            "criteria": ["clean", "film", "no_residue"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Minor soil/dust",
            "action": "Wash and Recycle",
            "criteria": ["dirty"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Heavily soiled, mixed types",
            "action": "Disposal / Energy Recovery",
            "criteria": ["heavily_soiled", "mixed"],
            "color": "#ef4444"
        }
    },
    "plaster board": {
        "Grade A": {
            "description": "Clean cuts, dry, no contamination",
            "action": "Gypsum Recycling (New Board)",
            "criteria": ["clean", "dry"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Small clean offcuts, minor dust",
            "action": "Soil Conditioner / Cement Additive",
            "criteria": ["small", "dusty"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Wet, painted, or contaminated",
            "action": "Specialized Disposal",
            "criteria": ["wet", "contaminated", "painted"],
            "color": "#ef4444"
        }
    },
    "cardboard": {
        "Grade A": {
            "description": "Dry, clean, unfolded",
            "action": "High Quality Pulp",
            "criteria": ["dry", "clean"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Minor moisture or dirt",
            "action": "Standard Recycling",
            "criteria": ["damp", "dirty"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Wet, oil-stained, rot",
            "action": "Composting / Energy",
            "criteria": ["wet", "oil", "rot"],
            "color": "#ef4444"
        }
    },
    "fabric": {
        "Grade A": {
            "description": "Clean, reusable textiles",
            "action": "Donation / Reuse",
            "criteria": ["clean", "intact"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Torn but clean",
            "action": "Fiber Recycling (Insulation)",
            "criteria": ["torn", "clean"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Soiled, wet, hazardous",
            "action": "Disposal",
            "criteria": ["soiled", "contaminated"],
            "color": "#ef4444"
        }
    },
    "fill dirt": {
        "Grade A": {
            "description": "Clean soil, no debris",
            "action": "Landscaping / Topsoil",
            "criteria": ["clean", "organic"],
            "color": "#22c55e"
        },
        "Grade B": {
            "description": "Mixed with small stones/clay",
            "action": "Backfill",
            "criteria": ["mixed", "stones"],
            "color": "#eab308"
        },
        "Grade C": {
            "description": "Contaminated (chemical/oil)",
            "action": "Hazardous Disposal",
            "criteria": ["contaminated"],
            "color": "#ef4444"
        }
    },
    "bin": {
        "Recyclable": {
            "description": "General Waste Bin",
            "action": "Review Contents",
            "criteria": ["container"],
            "color": "#22c55e"
        },
         "Non-recyclable": {
            "description": "Damaged/Contaminated Bin",
            "action": "Replace",
            "criteria": ["damaged"],
            "color": "#ef4444"
        }
    },
    "other": {
        "Recyclable": {
            "description": "Identifiable recyclable material",
            "action": "Sort for Appropriate Recycling",
            "criteria": ["identifiable"],
            "color": "#22c55e"
        },
        "Non-recyclable": {
            "description": "Mixed or hazardous waste",
            "action": "Proper Disposal Required",
            "criteria": ["mixed", "hazardous"],
            "color": "#ef4444"
        }
    }
}


settings = Settings()
