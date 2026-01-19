"""
Grade classification based on visual analysis of detected waste materials.
Uses computer vision techniques to assess condition and assign grades.
"""
import cv2
import numpy as np
from typing import Dict, Any, Tuple
from config import GRADE_DEFINITIONS


class GradeClassifier:
    """
    Assesses the grade/condition of detected waste materials
    using visual feature analysis.
    """
    
    def __init__(self):
        """Initialize the grade classifier."""
        pass
    
    def classify(self, crop: np.ndarray, waste_class: str) -> Dict[str, Any]:
        """
        Classify the grade of a waste material based on visual features.
        
        Args:
            crop: BGR image crop of the detected material
            waste_class: Type of waste (brick, concrete, metal, wood, plastic, other)
            
        Returns:
            Dictionary with grade, confidence, and analysis details
        """
        if crop is None or crop.size == 0:
            return self._default_grade(waste_class)
        
        # Extract visual features
        features = self._extract_features(crop)
        
        # Grade based on material type
        if waste_class == "brick":
            return self._grade_brick(features)
        elif waste_class == "concrete":
            return self._grade_concrete(features)
        elif waste_class == "metal":
            return self._grade_metal(features)
        elif waste_class == "wood":
            return self._grade_wood(features)
        elif waste_class == "plastic":
            return self._grade_plastic(features)
        else:
            return self._grade_other(features)
    
    def _extract_features(self, crop: np.ndarray) -> Dict[str, Any]:
        """Extract visual features for grading analysis."""
        # Resize for consistent analysis
        h, w = crop.shape[:2]
        if h < 10 or w < 10:
            return {"valid": False}
        
        resized = cv2.resize(crop, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        
        # Edge analysis for structural assessment
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Contour analysis for shape assessment
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Calculate edge straightness (for brick/concrete)
        edge_straightness = self._calculate_edge_straightness(contours)
        
        # Color uniformity
        color_std = np.std(hsv[:, :, 0])  # Hue variance
        saturation_mean = np.mean(hsv[:, :, 1])
        value_mean = np.mean(hsv[:, :, 2])
        
        # Texture analysis using Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_variance = laplacian.var()
        
        # Check for cracks using line detection
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 20, minLineLength=10, maxLineGap=5)
        crack_indicator = len(lines) if lines is not None else 0
        
        # Rust/corrosion detection (for metals)
        rust_score = self._detect_rust(hsv)
        
        # Rot detection (for wood)
        rot_score = self._detect_rot(hsv, gray)
        
        return {
            "valid": True,
            "edge_density": edge_density,
            "edge_straightness": edge_straightness,
            "color_uniformity": 1.0 - min(color_std / 90, 1.0),  # Normalize
            "saturation": saturation_mean / 255,
            "brightness": value_mean / 255,
            "texture_variance": texture_variance,
            "crack_indicator": crack_indicator,
            "rust_score": rust_score,
            "rot_score": rot_score,
            "original_size": (h, w)
        }
    
    def _calculate_edge_straightness(self, contours) -> float:
        """Calculate how straight the edges are (higher = straighter)."""
        if not contours:
            return 0.5
        
        straightness_scores = []
        for contour in contours:
            if len(contour) < 5:
                continue
            
            # Approximate contour with fewer points
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Straighter edges have fewer vertices after approximation
            # Normalize by original contour length
            ratio = len(approx) / max(len(contour), 1)
            straightness_scores.append(1.0 - ratio)
        
        return np.mean(straightness_scores) if straightness_scores else 0.5
    
    def _detect_rust(self, hsv: np.ndarray) -> float:
        """Detect rust/corrosion on metal surfaces."""
        # Rust colors: orange-brown (H: 5-25, high S, medium V)
        lower_rust = np.array([5, 50, 50])
        upper_rust = np.array([25, 255, 200])
        
        rust_mask = cv2.inRange(hsv, lower_rust, upper_rust)
        rust_ratio = np.sum(rust_mask > 0) / rust_mask.size
        
        return rust_ratio
    
    def _detect_rot(self, hsv: np.ndarray, gray: np.ndarray) -> float:
        """Detect rot in wood based on color and texture."""
        # Rotten wood tends to be darker and less saturated
        h, s, v = cv2.split(hsv)
        
        # Dark regions
        dark_mask = v < 80
        
        # Low saturation (grayed out)
        low_sat_mask = s < 50
        
        # Combined rot indicator
        rot_mask = np.logical_and(dark_mask, low_sat_mask)
        rot_ratio = np.sum(rot_mask) / rot_mask.size
        
        return rot_ratio
    
    def _grade_brick(self, features: Dict) -> Dict[str, Any]:
        """Grade brick based on IS 1077 visual criteria."""
        if not features.get("valid"):
            return self._default_grade("brick")
        
        # Score calculation (higher = better quality)
        score = 0.0
        
        # Edge straightness: sharp corners = first class
        score += features["edge_straightness"] * 0.35
        
        # Color uniformity: uniform deep color = first class
        score += features["color_uniformity"] * 0.25
        
        # Low crack indicator = better
        crack_penalty = min(features["crack_indicator"] / 20, 1.0)
        score += (1.0 - crack_penalty) * 0.25
        
        # Good brightness (not too dark = underburnt, not too light)
        brightness_score = 1.0 - abs(features["brightness"] - 0.5) * 2
        score += brightness_score * 0.15
        
        # Determine grade
        if score > 0.7:
            grade = "Grade A (First Class)"
        elif score > 0.45:
            grade = "Grade B (Second Class)"
        else:
            grade = "Grade C (Third Class)"
        
        grade_info = GRADE_DEFINITIONS["brick"][grade]
        
        return {
            "grade": grade,
            "confidence": min(score + 0.3, 0.95),
            "description": grade_info["description"],
            "action": grade_info["action"],
            "color": grade_info["color"],
            "analysis": {
                "edge_quality": f"{features['edge_straightness']*100:.0f}%",
                "color_uniformity": f"{features['color_uniformity']*100:.0f}%",
                "crack_detection": "Low" if crack_penalty < 0.3 else "Medium" if crack_penalty < 0.6 else "High"
            }
        }
    
    def _grade_concrete(self, features: Dict) -> Dict[str, Any]:
        """Grade concrete based on size and condition."""
        if not features.get("valid"):
            return self._default_grade("concrete")
        
        h, w = features["original_size"]
        piece_size = max(h, w)
        
        # Size-based grading (simulating mm from pixels)
        # This is a rough estimation for demo purposes
        if piece_size > 200:  # Large piece
            grade = "Grade 1"
            confidence = 0.75
        elif piece_size > 100:  # Medium piece
            grade = "Grade 2"
            confidence = 0.7
        else:  # Small piece
            grade = "Grade 3"
            confidence = 0.65
        
        grade_info = GRADE_DEFINITIONS["concrete"][grade]
        
        return {
            "grade": grade,
            "confidence": confidence,
            "description": grade_info["description"],
            "action": grade_info["action"],
            "color": grade_info["color"],
            "analysis": {
                "estimated_size": "Large" if piece_size > 200 else "Medium" if piece_size > 100 else "Small",
                "surface_condition": "Good" if features["texture_variance"] < 500 else "Weathered"
            }
        }
    
    def _grade_metal(self, features: Dict) -> Dict[str, Any]:
        """Grade metal based on rust and structural integrity."""
        if not features.get("valid"):
            return self._default_grade("metal")
        
        rust = features["rust_score"]
        
        if rust < 0.1:
            grade = "Grade A"
            confidence = 0.8
        elif rust < 0.35:
            grade = "Grade B"
            confidence = 0.75
        else:
            grade = "Grade C"
            confidence = 0.7
        
        grade_info = GRADE_DEFINITIONS["metal"][grade]
        
        return {
            "grade": grade,
            "confidence": confidence,
            "description": grade_info["description"],
            "action": grade_info["action"],
            "color": grade_info["color"],
            "analysis": {
                "rust_level": f"{rust*100:.0f}%",
                "surface_condition": "Clean" if rust < 0.1 else "Moderate corrosion" if rust < 0.35 else "Heavy corrosion"
            }
        }
    
    def _grade_wood(self, features: Dict) -> Dict[str, Any]:
        """Grade wood based on rot and defects."""
        if not features.get("valid"):
            return self._default_grade("wood")
        
        rot = features["rot_score"]
        cracks = features["crack_indicator"]
        
        # Combined damage score
        damage = rot * 0.7 + min(cracks / 30, 1.0) * 0.3
        
        if damage < 0.15:
            grade = "Grade A"
            confidence = 0.75
        elif damage < 0.4:
            grade = "Grade B"
            confidence = 0.7
        else:
            grade = "Grade C"
            confidence = 0.65
        
        grade_info = GRADE_DEFINITIONS["wood"][grade]
        
        return {
            "grade": grade,
            "confidence": confidence,
            "description": grade_info["description"],
            "action": grade_info["action"],
            "color": grade_info["color"],
            "analysis": {
                "rot_detection": f"{rot*100:.0f}%",
                "crack_level": "Low" if cracks < 10 else "Medium" if cracks < 20 else "High"
            }
        }
    
    def _grade_plastic(self, features: Dict) -> Dict[str, Any]:
        """Grade plastic based on condition and cleanliness."""
        if not features.get("valid"):
            return self._default_grade("plastic")
        
        # Use color uniformity and brightness as cleanliness indicators
        cleanliness = (features["color_uniformity"] + features["brightness"]) / 2
        
        if cleanliness > 0.6:
            grade = "Grade A"
            confidence = 0.7
        elif cleanliness > 0.35:
            grade = "Grade B"
            confidence = 0.65
        else:
            grade = "Grade C"
            confidence = 0.6
        
        grade_info = GRADE_DEFINITIONS["plastic"][grade]
        
        return {
            "grade": grade,
            "confidence": confidence,
            "description": grade_info["description"],
            "action": grade_info["action"],
            "color": grade_info["color"],
            "analysis": {
                "cleanliness": f"{cleanliness*100:.0f}%",
                "condition": "Good" if cleanliness > 0.6 else "Fair" if cleanliness > 0.35 else "Poor"
            }
        }
    
    def _grade_other(self, features: Dict) -> Dict[str, Any]:
        """Grade other/unknown materials."""
        grade_info = GRADE_DEFINITIONS["other"]["Recyclable"]
        
        return {
            "grade": "Unknown",
            "confidence": 0.5,
            "description": "Material requires manual inspection",
            "action": "Manual Assessment Required",
            "color": "#6b7280",
            "analysis": {
                "status": "Requires human verification"
            }
        }
    
    def _default_grade(self, waste_class: str) -> Dict[str, Any]:
        """Return default grade when analysis fails."""
        return {
            "grade": "Unknown",
            "confidence": 0.3,
            "description": "Could not analyze material condition",
            "action": "Manual Inspection Required",
            "color": "#6b7280",
            "analysis": {}
        }
