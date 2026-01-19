"""
Mask-based analysis for material grading.
Uses segmentation masks to calculate physical properties (Edge Intactness, Rectangularity, Surface Quality)
to determine reusability grades (A/B/C) based on strict mathematical formulas.

Industry-Standard Improvements:
- Material-specific surface quality (roughness expected for concrete, penalized for metal)
- Internal crack detection using Canny edge detection
- Compact ratio as volume proxy
- Shadow-resistant color analysis using IQR instead of std deviation
"""
import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional, List


class MaskAnalyzer:
    """
    Analyzes segmentation masks to extract physical properties for grading.
    """
    
    # Calibration: Default pixels per cm (assumes ~10 px/cm)
    PIXELS_PER_CM = 10.0
    
    # Material categories for different analysis approaches
    ROUGH_MATERIALS = {'concrete', 'brick', 'fill dirt'}  # Roughness is expected
    SMOOTH_MATERIALS = {'metal', 'hard plastic', 'soft plastic', 'plastic'}  # Roughness is bad
    ORGANIC_MATERIALS = {'wood', 'cardboard', 'fabric'}  # Check for rot/decay
    
    def __init__(self, pixels_per_cm: float = 10.0):
        self.pixels_per_cm = pixels_per_cm
    
    def analyze(self, image: np.ndarray, mask: np.ndarray, waste_class: str, 
                generate_visualizations: bool = True) -> Dict[str, Any]:
        """
        Analyze a mask to determine grade.
        
        Args:
            image: BGR image
            mask: Binary mask (0/1)
            waste_class: Material type
            generate_visualizations: Whether to generate visualization images
        """
        if mask.max() > 1:
            mask = (mask > 127).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)
        
        cls = waste_class.lower()
            
        # 1. Calculate Core Metrics
        area_metrics = self._calculate_area_metrics(mask)
        edge_metrics = self._calculate_edge_intactness(mask)
        shape_metrics = self._calculate_shape_descriptors(mask)
        compact_metrics = self._calculate_compact_ratio(mask)
        
        # 2. Material-Specific Surface Analysis
        surface_metrics = self._calculate_surface_quality_for_class(image, mask, cls)
        
        # 3. Internal Crack Detection (material-aware)
        crack_metrics = self._detect_internal_cracks(image, mask, cls)
        
        # Combine into features
        features = {
            **area_metrics,
            **edge_metrics,
            **shape_metrics,
            **compact_metrics,
            **surface_metrics,
            **crack_metrics
        }
        
        # 4. Determine Grade based on Class-Specific Rules
        grade_result = self._determine_grade(waste_class, features)
        
        # 5. Generate Visualizations (optional, for frontend display)
        visualizations = {}
        if generate_visualizations:
            visualizations = self._generate_visualizations(image, mask, features, cls)
        
        return {
            "physical_properties": features,
            "grade": grade_result['grade'],
            "grade_confidence": grade_result['confidence'],
            "grade_reason": grade_result['reason'],
            "reusability": grade_result['reusability'],
            "action": grade_result['action'],
            "color_analysis": surface_metrics,  # Keep for compatibility
            "edge_analysis": edge_metrics,      # Keep for compatibility
            "visualizations": visualizations    # NEW: Visualization images
        }

    def _calculate_area_metrics(self, mask: np.ndarray) -> Dict[str, float]:
        """Calculate area in pixels and cm2."""
        area_pixels = int(np.sum(mask > 0))
        # Use configurable pixels_per_cm
        area_cm2 = area_pixels / (self.pixels_per_cm ** 2)
        return {"area_pixels": area_pixels, "estimated_area_cm2": round(area_cm2, 2)}

    def _calculate_edge_intactness(self, mask: np.ndarray) -> Dict[str, float]:
        """
        Calculate Edge Intactness (E).
        Formula: E = 0.5 * Convexity + 0.3 * Solidity + 0.2 * (1 - RoughEdgeRatio)
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"edge_intactness": 0.0, "convexity": 0.0, "solidity": 0.0, "edge_quality": "poor"}
            
        cnt = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(cnt, True)
        area = cv2.contourArea(cnt)
        
        # Convex Hull
        hull = cv2.convexHull(cnt)
        hull_perimeter = cv2.arcLength(hull, True)
        hull_area = cv2.contourArea(hull)
        
        # Convexity (Perimeter Ratio)
        convexity = hull_perimeter / perimeter if perimeter > 0 else 0
        
        # Solidity (Area Ratio)
        solidity = area / hull_area if hull_area > 0 else 0
        
        # Rough Edge Ratio (simplified polygon vertex analysis)
        epsilon = 0.01 * perimeter
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        
        # Check angle of vertices (sharp angles = rough)
        sharp_vertices = 0
        if len(approx) > 3:
            for i in range(len(approx)):
                p1 = approx[i-1][0]
                p2 = approx[i][0]
                p3 = approx[(i+1) % len(approx)][0]
                
                # Vector angles
                v1 = p1 - p2
                v2 = p3 - p2
                angle = self._angle_between(v1, v2)
                if angle < 80 or angle > 190: # Sharp or re-entrant
                    sharp_vertices += 1
                    
        rough_edge_ratio = sharp_vertices / len(approx) if len(approx) > 0 else 1.0
        
        # Final Formula
        edge_intactness = (0.5 * convexity) + (0.3 * solidity) + (0.2 * (1.0 - rough_edge_ratio))
        
        # Qualitative label
        if edge_intactness > 0.85: q = "excellent"
        elif edge_intactness > 0.7: q = "good" 
        else: q = "poor"
        
        return {
            "edge_intactness": round(edge_intactness, 3),
            "convexity": round(convexity, 3),
            "solidity": round(solidity, 3),
            "rough_edge_ratio": round(rough_edge_ratio, 3),
            "edge_quality": q
        }

    def _calculate_shape_descriptors(self, mask: np.ndarray) -> Dict[str, float]:
        """Calculate Rectangularity and Aspect Ratio."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"rectangularity": 0.0, "aspect_ratio": 1.0, "width": 0, "height": 0}
            
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        
        # Minimum Area Rect (Rotated)
        rect = cv2.minAreaRect(cnt)
        (center, (w, h), angle) = rect
        rect_area = w * h
        
        rectangularity = area / rect_area if rect_area > 0 else 0
        aspect_ratio = w / h if h > 0 else 0
        # Normalize Aspect Ratio (always >= 1)
        if aspect_ratio < 1: 
            aspect_ratio = 1 / aspect_ratio
            w, h = h, w # Swap for logical W/H
            
        return {
            "rectangularity": round(rectangularity, 3),
            "aspect_ratio": round(aspect_ratio, 2),
            "width_cm": round(w / self.pixels_per_cm, 1),
            "height_cm": round(h / self.pixels_per_cm, 1)
        }

    def _calculate_compact_ratio(self, mask: np.ndarray) -> Dict[str, float]:
        """
        Calculate Compact Ratio as a proxy for volume/bulkiness.
        Formula: compact_ratio = (4 * π * Area) / Perimeter²
        
        - Value close to 1.0 = circular/bulky (structural)
        - Value close to 0 = elongated/thin (scrap/sheet)
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"compact_ratio": 0.0, "is_bulky": False}
            
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        
        if perimeter == 0:
            return {"compact_ratio": 0.0, "is_bulky": False}
        
        # Isoperimetric quotient (circularity)
        compact_ratio = (4.0 * np.pi * area) / (perimeter ** 2)
        
        # Bulky objects have compact_ratio > 0.5 (closer to circle/square)
        # Thin/elongated objects have compact_ratio < 0.3
        is_bulky = compact_ratio > 0.5
        
        return {
            "compact_ratio": round(compact_ratio, 3),
            "is_bulky": is_bulky
        }

    def _detect_internal_cracks(self, image: np.ndarray, mask: np.ndarray, 
                                  waste_class: str = "") -> Dict[str, Any]:
        """
        Detect internal cracks/defects inside the mask using Canny edge detection.
        Only applies to structural materials (concrete, brick).
        """
        # ONLY detect cracks for structural materials
        STRUCTURAL_MATERIALS = {'concrete', 'brick'}
        if waste_class.lower() not in STRUCTURAL_MATERIALS:
            # Skip crack detection for wood, plastic, metal, cardboard, etc.
            return {"crack_density": 0.0, "crack_count": 0, "has_cracks": False, "crack_severity": "none"}
        
        mask_bool = mask > 0
        if not np.any(mask_bool):
            return {"crack_density": 0.0, "crack_count": 0, "has_cracks": False, "crack_severity": "none"}
        
        # Material-specific parameters
        # Rough materials (concrete, brick) have natural texture - need VERY strict thresholds
        is_rough_material = waste_class.lower() in self.ROUGH_MATERIALS
        
        if is_rough_material:
            # Very high Canny thresholds to ignore texture completely
            canny_low, canny_high = 150, 250
            min_line_length = 60  # Only very long lines (real structural cracks)
            hough_threshold = 80  # Very strict line detection
            blur_size = 7  # Strong blur to smooth out texture
            # Extremely strict severity thresholds for rough materials
            # Concrete texture can easily produce 30+ "lines" - need much higher bar
            severe_density, severe_count = 0.35, 50
            moderate_density, moderate_count = 0.25, 35
            minor_density, minor_count = 0.15, 20
        else:
            # Standard thresholds for smooth materials
            canny_low, canny_high = 50, 150
            min_line_length = 20
            hough_threshold = 30
            blur_size = 0  # No blur for smooth materials
            severe_density, severe_count = 0.15, 10
            moderate_density, moderate_count = 0.08, 5
            minor_density, minor_count = 0.03, 2
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise (configurable per material)
        if blur_size > 0:
            gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        
        # Apply Canny edge detection with material-specific thresholds
        edges = cv2.Canny(gray, canny_low, canny_high)
        
        # Erode mask to ignore boundary edges
        kernel = np.ones((5, 5), np.uint8)
        eroded_mask = cv2.erode(mask, kernel, iterations=2)
        
        # Count internal edges (edges inside the eroded mask)
        internal_edges = edges & eroded_mask
        edge_pixels = np.sum(internal_edges > 0)
        mask_area = np.sum(eroded_mask > 0)
        
        if mask_area == 0:
            return {"crack_density": 0.0, "has_cracks": False, "crack_severity": "none"}
        
        # Crack density = edge pixels / mask area
        crack_density = edge_pixels / mask_area
        
        # Detect long linear edges (potential cracks) using Hough Lines
        lines = cv2.HoughLinesP(internal_edges, 1, np.pi/180, threshold=hough_threshold, 
                                minLineLength=min_line_length, maxLineGap=5)
        crack_count = len(lines) if lines is not None else 0
        
        # Severity levels with material-specific thresholds
        if crack_density > severe_density or crack_count > severe_count:
            severity = "severe"
            has_cracks = True
        elif crack_density > moderate_density or crack_count > moderate_count:
            severity = "moderate"
            has_cracks = True
        elif crack_density > minor_density or crack_count > minor_count:
            severity = "minor"
            has_cracks = True
        else:
            severity = "none"
            has_cracks = False
        
        return {
            "crack_density": round(crack_density, 4),
            "crack_count": crack_count,
            "has_cracks": has_cracks,
            "crack_severity": severity
        }

    def _calculate_surface_quality_for_class(self, image: np.ndarray, mask: np.ndarray, 
                                              waste_class: str) -> Dict[str, Any]:
        """
        Calculate Surface Quality with material-specific logic.
        
        - Rough materials (concrete/brick): Ignore texture, check for stains/discoloration
        - Smooth materials (metal/plastic): Penalize roughness (rust/scratches)
        - Organic materials (wood): Check for rot (dark patches)
        """
        mask_bool = mask > 0
        if not np.any(mask_bool):
            return {"surface_quality": 0.0, "contamination_level": "unknown"}
        
        img_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        pixels = img_hsv[mask_bool]
        
        # Shadow-resistant color analysis using IQR instead of std deviation
        h_vals = pixels[:, 0].astype(float)
        s_vals = pixels[:, 1].astype(float)
        v_vals = pixels[:, 2].astype(float)
        
        # Use IQR (interquartile range) - less sensitive to shadows
        s_iqr = np.percentile(s_vals, 75) - np.percentile(s_vals, 25)
        v_iqr = np.percentile(v_vals, 75) - np.percentile(v_vals, 25)
        
        # Median values for reference
        s_median = np.median(s_vals)
        v_median = np.median(v_vals)
        
        # Texture analysis
        texture = self._calculate_texture_metrics(image, mask)
        tex_score = texture.get("texture_score", 0)
        
        # --- MATERIAL-SPECIFIC LOGIC ---
        cls = waste_class.lower()
        
        if cls in self.ROUGH_MATERIALS:
            # For concrete/brick: IGNORE texture roughness
            # Focus on color uniformity (stains/contamination)
            # High color variance = contaminated
            contamination_score = (s_iqr * 0.5) + (v_iqr * 0.5)
            # Normalize: 60 IQR = 0 quality
            surface_quality = max(0, 1.0 - (contamination_score / 60.0))
            
        elif cls in self.SMOOTH_MATERIALS:
            # For metal/plastic: Penalize roughness (rust, scratches)
            # High texture = corroded/damaged
            contamination_score = (s_iqr * 0.3) + (v_iqr * 0.2) + (min(tex_score, 500) / 500.0 * 50.0)
            surface_quality = max(0, 1.0 - (contamination_score / 80.0))
            
        elif cls in self.ORGANIC_MATERIALS:
            # For wood: Check for rot (dark value patches, high saturation variance)
            # Low V median + high V variance = rot
            rot_indicator = (1.0 - v_median / 255.0) * 0.5 + (v_iqr / 100.0) * 0.5
            contamination_score = rot_indicator * 50 + (s_iqr * 0.3)
            surface_quality = max(0, 1.0 - (contamination_score / 50.0))
            
        else:
            # Default: balanced approach
            contamination_score = (s_iqr * 0.4) + (v_iqr * 0.3) + (min(tex_score, 500) / 500.0 * 30.0)
            surface_quality = max(0, 1.0 - (contamination_score / 50.0))
        
        # Contamination level
        if surface_quality >= 0.8:
            c_level = "low"
        elif surface_quality >= 0.5:
            c_level = "medium"
        else:
            c_level = "high"
        
        return {
            "surface_quality": round(surface_quality, 3),
            "contamination_level": c_level,
            "texture_score": round(tex_score, 1),
            "color_iqr_s": round(s_iqr, 1),
            "color_iqr_v": round(v_iqr, 1),
            "value_median": round(v_median, 1)
        }

    def _calculate_texture_metrics(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """
        Calculate Texture/Roughness using Laplacian Variance.
        High Variance = Rough (Concrete, Rust, Debris)
        Low Variance = Smooth (Plastic, Painted Metal, Glass)
        """
        if mask.max() == 0:
             return {"texture_score": 0.0, "roughness": "unknown"}

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Laplacian to detect edges/texture
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Calculate variance only within the mask
        mask_bool = mask > 0
        if not np.any(mask_bool):
             return {"texture_score": 0.0, "roughness": "unknown"}
             
        texture_variance = np.var(laplacian[mask_bool])
        
        # Normalize/Clip (Empirical thresholds: Smooth < 100, Rough > 500)
        norm_roughness = min(1.0, texture_variance / 1000.0)
        
        return {
            "texture_score": round(texture_variance, 1),
            "roughness_normalized": round(norm_roughness, 2)
        }

    def _angle_between(self, v1, v2):
        """Calculate angle between two vectors in degrees."""
        if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0: return 0
        unit_v1 = v1 / np.linalg.norm(v1)
        unit_v2 = v2 / np.linalg.norm(v2)
        dot = np.clip(np.dot(unit_v1, unit_v2), -1.0, 1.0)
        return np.degrees(np.arccos(dot))

    def _determine_grade(self, waste_class: str, f: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply Decision Tree Rules for Grading.
        Updated with crack detection and material-specific logic.
        """
        cls = waste_class.lower()
        
        # RESTRICTED GRADING: Only grade specific structural materials
        SUPPORTED_CLASSES = {'brick', 'concrete', 'wood', 'metal'}
        
        if cls not in SUPPORTED_CLASSES:
             return {
                "grade": "N/A", 
                "confidence": 0.0, 
                "reusability": "Unknown", 
                "action": "Manual Sort", 
                "reason": f"Grading not applicable for {waste_class}"
            }

        grade, conf, reusability, action, reason = "Grade C", 0.5, "Low", "Recycle/Dispose", "Does not meet criteria"
        
        # Common crack check - severe cracks always downgrade
        has_severe_cracks = f.get('crack_severity', 'none') == 'severe'
        has_moderate_cracks = f.get('crack_severity', 'none') == 'moderate'
        
        # --- BRICK ---
        if cls == "brick":
            # Rule: Intactness > 0.82 AND Rectangularity > 0.88 AND no severe cracks
            if (f['edge_intactness'] > 0.82 and f['rectangularity'] > 0.88 and 
                f['estimated_area_cm2'] > 100 and not has_severe_cracks and not has_moderate_cracks):
                grade = "Grade A"
                conf = 0.90
                reusability = "High - Direct Reuse"
                action = "Clean and palletize for masonry"
                reason = "Intact edges, rectangular shape, no internal cracks"
            elif (f['edge_intactness'] > 0.70 and f['rectangularity'] > 0.75 and not has_severe_cracks):
                 grade = "Grade B"
                 conf = 0.75
                 reusability = "Medium - Non-structural"
                 action = "Use for landscaping or infill"
                 reason = "Minor chipping or hairline cracks"
            else:
                 grade = "Grade C"
                 reusability = "Low - Aggregate"
                 action = "Crush for aggregate"
                 if has_severe_cracks:
                     reason = "Severe internal cracks detected"
                 else:
                     reason = f"Broken edges (E={f['edge_intactness']:.2f}) or irregular"

        # --- CONCRETE ---
        elif cls == "concrete":
            # PILE DETECTION: If very large area + very low surface quality = likely a pile/rubble
            # NOT a single solid block. High texture variance = mixed materials
            is_likely_pile = (f['estimated_area_cm2'] > 5000 and f['surface_quality'] < 0.4)
            
            if is_likely_pile:
                # Downgrade piles - they need bulk processing, not direct reuse
                grade = "Grade B"
                conf = 0.70
                reusability = "Medium - Bulk Aggregate"
                action = "Process as bulk pile - crush for aggregate"
                reason = f"Large area ({f['estimated_area_cm2']:.0f}cm²) with high texture variance - likely mixed rubble pile"
            else:
                # Rule: Structural Block needs AREA + SOLIDITY + COMPACT_RATIO + no cracks
                # Lowered solidity threshold from 0.90 to 0.85 for natural concrete variation
                is_structural = (f['estimated_area_cm2'] > 350 and f['solidity'] > 0.85 and 
                               f.get('compact_ratio', 0) > 0.4 and f['rectangularity'] > 0.75)
                
                if is_structural and not has_severe_cracks and not has_moderate_cracks:
                    grade = "Grade A"
                    conf = 0.85
                    reusability = "High - Structural Block"
                    action = "Direct reuse as block/barrier"
                    reason = f"Large solid block (Area={f['estimated_area_cm2']:.0f}cm², Solidity={f['solidity']:.2f})"
                elif f['estimated_area_cm2'] > 100 and not has_severe_cracks:
                    grade = "Grade B"
                    conf = 0.75
                    reusability = "Medium - Large Aggregate"
                    action = "Crush for sub-base"
                    # Explain why it's not Grade A
                    if f['solidity'] <= 0.85:
                        reason = f"Solidity too low ({f['solidity']:.2f} < 0.85)"
                    elif f.get('compact_ratio', 0) <= 0.4:
                        reason = f"Shape too flat/elongated (Compact={f.get('compact_ratio', 0):.2f})"
                    elif has_moderate_cracks:
                        reason = "Minor structural cracks detected"
                    else:
                        reason = "Medium size fragment"
                else:
                    grade = "Grade C"
                    reusability = "Low - Fine Aggregate"
                    action = "Crush for filler"
                    if has_severe_cracks:
                        reason = "Cracked/weak structure"
                    else:
                        reason = "Small rubble/fines"

        # --- WOOD ---
        elif cls == "wood":
            # Rule: Beam (High Aspect) OR Plywood (Large Area + Rectangular)
            # Check for rot using surface quality
            is_beam = f['aspect_ratio'] > 3.0
            is_plywood = (f['aspect_ratio'] < 2.0 and f['estimated_area_cm2'] > 500 and f['rectangularity'] > 0.85)
            has_rot = f['surface_quality'] < 0.5  # Low surface quality = likely rot

            if (is_beam or is_plywood) and f['surface_quality'] > 0.7 and not has_rot:
                grade = "Grade A"
                conf = 0.80
                reusability = "High - Beam/Panel"
                action = "Denail and reuse in framing"
                reason = "Clean structural timber or panel, no rot"
            elif (f['aspect_ratio'] > 2.0 or f['estimated_area_cm2'] > 200) and f['surface_quality'] > 0.4:
                grade = "Grade B"
                conf = 0.70
                reusability = "Medium - Short Cut"
                action = "Use for blocking or formwork"
                reason = "Short length or minor weathering"
            else:
                grade = "Grade C"
                reusability = "Low - Chip/Fuel"
                action = "Chipping for biomass"
                if has_rot:
                    reason = "Rot detected (dark patches/decay)"
                else:
                    reason = "Scrap pieces"
        
        # --- METAL ---
        elif cls == "metal":
            # Rule: Surface Quality (Smoothness = no rust)
            # For metal, texture roughness matters - it indicates corrosion
            if f['surface_quality'] > 0.8:
                grade = "Grade A"
                conf = 0.85
                reusability = "High - Structural"
                action = "Direct reuse"
                reason = "Clean smooth surface, no rust"
            elif f['surface_quality'] > 0.55:
                grade = "Grade B"
                conf = 0.70
                reusability = "Medium - Scrap"
                action = "Smelt/Recycle"
                reason = "Surface oxidation/minor rust present"
            else:
                grade = "Grade C"
                reusability = "Low - Heavily Corroded"
                action = "Recycle with treatment"
                reason = "Heavy corrosion/rough surface"

        # --- DEFAULT ---
        else:
             grade = "Grade C"
             action = "Sort for specialized recycling"
             reason = "Material type requires manual check"

        return {
            "grade": grade, "confidence": conf, "reusability": reusability, 
            "action": action, "reason": reason
        }

    def analyze_bulk(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze a collection of detections as a bulk pile.
        Calculates Purity (Contamination %) and D50 (Grain Size).
        """
        if not detections:
            return {}

        total_area = 0
        areas = []
        class_areas = {}
        
        # 1. Aggregate Data
        for det in detections:
            # Safely get area, defaulting to 0 if analysis failed
            analysis = det.get("analysis", {}).get("physical_properties", {})
            area = analysis.get("estimated_area_cm2", 0)
            cls = det.get("waste_type", "unknown").lower()
            
            if area > 0:
                total_area += area
                areas.append(area)
                class_areas[cls] = class_areas.get(cls, 0) + area
        
        if total_area == 0:
            return {"bulk_status": "empty"}

        # 2. Calculate Purity (Dominant Material %)
        dominant_cls = max(class_areas, key=class_areas.get)
        dominant_area = class_areas[dominant_cls]
        purity_pct = (dominant_area / total_area) * 100.0
        
        # 3. Calculate Grain Size Distribution (D values)
        areas.sort() # Small to Large
        n = len(areas)
        
        # Helper for percentiles
        def get_d_value(percentile):
            idx = int(percentile * n)
            return areas[min(idx, n-1)]
            
        d10 = get_d_value(0.10)
        d50 = get_d_value(0.50) # Median
        d90 = get_d_value(0.90)
        
        # 4. Grading based on D50 (Aggregate Grading)
        # Simplified: > 50cm2 is Coarse (A), < 10cm2 is Fines (C), Else Medium (B)
        bulk_grade = "Grade B (Medium Aggregate)"
        if purity_pct < 90.0:
            bulk_grade = "Grade C (Mixed/Contaminated)"
        elif d50 > 50:
            bulk_grade = "Grade A (Coarse Aggregate)"
        elif d50 < 10:
            bulk_grade = "Grade C (Fines/Fill)"
            
        return {
            "mode": "bulk",
            "dominant_material": dominant_cls,
            "purity_percentage": round(purity_pct, 1),
            "d10_cm2": round(d10, 1),
            "d50_cm2_median": round(d50, 1),
            "d90_cm2": round(d90, 1),
            "bulk_grade": bulk_grade,
            "total_material_area_cm2": round(total_area, 1),
            "particle_count": n
        }

    # =========================================================================
    # VISUALIZATION GENERATION METHODS
    # =========================================================================
    
    def _generate_visualizations(self, image: np.ndarray, mask: np.ndarray, 
                                  features: Dict[str, Any], waste_class: str) -> Dict[str, str]:
        """
        Generate all visualization images for the analysis.
        Returns base64 encoded images.
        """
        import base64
        
        # Get crop region from mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {}
        
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Pad the crop slightly
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(image.shape[1], x + w + pad)
        y2 = min(image.shape[0], y + h + pad)
        
        # Crop image and mask to region of interest
        crop_img = image[y1:y2, x1:x2].copy()
        crop_mask = mask[y1:y2, x1:x2].copy()
        
        visualizations = {}
        
        # 1. Mask Overlay
        try:
            vis_mask = self._vis_mask_overlay(crop_img, crop_mask, waste_class)
            visualizations["mask_overlay"] = self._encode_image(vis_mask)
        except Exception as e:
            pass
        
        # 2. Edge Contours
        try:
            vis_edge = self._vis_edge_contours(crop_img, crop_mask, features)
            visualizations["edge_contours"] = self._encode_image(vis_edge)
        except Exception as e:
            pass
        
        # 3. Crack Detection
        try:
            vis_crack = self._vis_crack_detection(crop_img, crop_mask, waste_class)
            visualizations["crack_detection"] = self._encode_image(vis_crack)
        except Exception as e:
            pass
        
        # 4. Texture Map
        try:
            vis_texture = self._vis_texture_map(crop_img, crop_mask)
            visualizations["texture_map"] = self._encode_image(vis_texture)
        except Exception as e:
            pass
        
        # 5. Color Uniformity
        try:
            vis_color = self._vis_color_uniformity(crop_img, crop_mask)
            visualizations["color_uniformity"] = self._encode_image(vis_color)
        except Exception as e:
            pass
        
        return visualizations
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode numpy image to base64 string."""
        import base64
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{b64}"
    
    def _vis_mask_overlay(self, image: np.ndarray, mask: np.ndarray, waste_class: str) -> np.ndarray:
        """
        Visualization 1: Colored mask overlay on original image.
        Shows segmentation accuracy.
        """
        # Material-specific colors (BGR)
        CLASS_COLORS = {
            "brick": (0, 0, 255),       # Red
            "concrete": (128, 128, 128), # Gray
            "metal": (255, 165, 0),     # Orange
            "wood": (19, 69, 139),      # Brown
            "hard plastic": (255, 0, 255), # Magenta
            "soft plastic": (255, 192, 203), # Pink
            "plastic": (255, 255, 0),   # Cyan
        }
        color = CLASS_COLORS.get(waste_class.lower(), (0, 255, 0))  # Default green
        
        # Create overlay
        overlay = image.copy()
        mask_bool = mask > 0
        overlay[mask_bool] = cv2.addWeighted(
            overlay[mask_bool], 0.5, 
            np.full_like(overlay[mask_bool], color), 0.5, 0
        )
        
        # Draw contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
        
        return overlay
    
    def _vis_edge_contours(self, image: np.ndarray, mask: np.ndarray, 
                           features: Dict[str, Any]) -> np.ndarray:
        """
        Visualization 2: Edge analysis with contours and convex hull.
        Shows edge intactness calculation.
        """
        vis = image.copy()
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return vis
        
        cnt = max(contours, key=cv2.contourArea)
        
        # Draw original contour (white)
        cv2.drawContours(vis, [cnt], -1, (255, 255, 255), 2)
        
        # Draw convex hull (green - ideal shape)
        hull = cv2.convexHull(cnt)
        cv2.drawContours(vis, [hull], -1, (0, 255, 0), 2)
        
        # Draw simplified polygon (blue)
        epsilon = 0.01 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        cv2.drawContours(vis, [approx], -1, (255, 0, 0), 1)
        
        # Draw vertices as circles
        for pt in approx:
            cv2.circle(vis, tuple(pt[0]), 4, (0, 0, 255), -1)
        
        # Add metrics text
        edge_score = features.get('edge_intactness', 0)
        solidity = features.get('solidity', 0)
        cv2.putText(vis, f"Edge: {edge_score:.2f}", (5, 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(vis, f"Solid: {solidity:.2f}", (5, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis
    
    def _vis_crack_detection(self, image: np.ndarray, mask: np.ndarray, 
                              waste_class: str = "") -> np.ndarray:
        """
        Visualization 3: Crack detection overlay.
        Shows internal edges/cracks in red. Material-aware thresholds.
        """
        vis = image.copy()
        
        # Material-specific parameters (same as analysis)
        is_rough_material = waste_class.lower() in self.ROUGH_MATERIALS
        
        if is_rough_material:
            # Same strict thresholds as analysis
            canny_low, canny_high = 150, 250
            min_line_length = 60
            hough_threshold = 80
            blur_size = 7
        else:
            canny_low, canny_high = 50, 150
            min_line_length = 20
            hough_threshold = 30
            blur_size = 0
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply blur for rough materials
        if blur_size > 0:
            gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        
        edges = cv2.Canny(gray, canny_low, canny_high)
        
        # Erode mask to exclude boundary
        kernel = np.ones((5, 5), np.uint8)
        eroded_mask = cv2.erode(mask, kernel, iterations=2)
        
        # Internal edges only
        internal_edges = edges & eroded_mask
        
        # Highlight cracks in red
        vis[internal_edges > 0] = [0, 0, 255]  # Red
        
        # Draw mask boundary in white
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 255), 1)
        
        # Detect and draw lines (cracks) with material-aware thresholds
        lines = cv2.HoughLinesP(internal_edges, 1, np.pi/180, threshold=hough_threshold, 
                                minLineLength=min_line_length, maxLineGap=5)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)  # Yellow lines
        
        return vis
    
    def _vis_texture_map(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Visualization 4: Texture/roughness heatmap.
        Shows Laplacian variance as a heatmap.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Laplacian for texture
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_abs = np.abs(laplacian)
        
        # Normalize to 0-255
        lap_norm = np.clip(lap_abs / lap_abs.max() * 255, 0, 255).astype(np.uint8)
        
        # Apply colormap
        heatmap = cv2.applyColorMap(lap_norm, cv2.COLORMAP_JET)
        
        # Mask out background
        mask_3ch = cv2.merge([mask, mask, mask])
        heatmap = cv2.bitwise_and(heatmap, heatmap, mask=mask)
        
        # Blend with original
        vis = cv2.addWeighted(image, 0.3, heatmap, 0.7, 0)
        
        # Restore background
        mask_inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(image, image, mask=mask_inv)
        vis = cv2.add(vis, bg)
        
        return vis
    
    def _vis_color_uniformity(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Visualization 5: Color uniformity/contamination heatmap.
        Highlights regions with high color variance (potential contamination).
        """
        img_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Get masked pixels
        mask_bool = mask > 0
        if not np.any(mask_bool):
            return image.copy()
        
        # Calculate local variance using blur difference
        v_channel = img_hsv[:, :, 2].astype(float)
        
        # Gaussian blur
        blurred = cv2.GaussianBlur(v_channel, (15, 15), 0)
        
        # Local deviation from blur (higher = more variance)
        deviation = np.abs(v_channel - blurred)
        
        # Normalize
        dev_norm = np.clip(deviation / 50 * 255, 0, 255).astype(np.uint8)
        
        # Apply colormap (green = uniform, red = high variance)
        heatmap = cv2.applyColorMap(dev_norm, cv2.COLORMAP_RDYlGn)
        
        # Mask out background
        heatmap = cv2.bitwise_and(heatmap, heatmap, mask=mask)
        
        # Blend with original
        vis = cv2.addWeighted(image, 0.4, heatmap, 0.6, 0)
        
        # Restore background
        mask_inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(image, image, mask=mask_inv)
        vis = cv2.add(vis, bg)
        
        return vis
