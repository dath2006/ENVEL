"""
FastAPI backend for C&D Waste Classification API.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn

from config import settings, WASTE_CLASSES, GRADE_DEFINITIONS
from ml.inference import get_pipeline


# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Construction & Demolition Waste Classification with Grade-Level Assessment"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for frontend
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


# Response models
class DetectionResult(BaseModel):
    bbox: List[int]
    waste_type: str
    detection_confidence: float
    grade: str
    grade_confidence: float
    description: str
    action: str
    color: str
    analysis: Dict[str, Any]
    crop: Optional[str] = None  # Base64 string of the crop


class AnalysisResponse(BaseModel):
    detections: List[DetectionResult]
    summary: Dict[str, int]
    annotated_image: str


class MaterialInfo(BaseModel):
    name: str
    grades: Dict[str, Dict[str, Any]]


# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the frontend HTML page."""
    index_path = frontend_path / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(), status_code=200)
    return HTMLResponse(content="<h1>Frontend not found. Please create frontend/index.html</h1>", status_code=404)


@app.get("/styles.css")
async def serve_css():
    """Serve the CSS file."""
    css_path = frontend_path / "styles.css"
    if css_path.exists():
        return FileResponse(css_path, media_type="text/css")
    raise HTTPException(status_code=404, detail="CSS file not found")


@app.get("/app.js")
async def serve_js():
    """Serve the JavaScript file."""
    js_path = frontend_path / "app.js"
    if js_path.exists():
        return FileResponse(js_path, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="JavaScript file not found")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": settings.APP_VERSION}


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
    skip_postprocessing: bool = False
):
    """
    Analyze an uploaded image for waste classification and grading.
    
    Args:
        file: Uploaded image file
        skip_postprocessing: If True, skip NMS and filtering (for testing)
        
    Returns:
        AnalysisResponse with detections, grades, and annotated image
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    extension = file.filename.split(".")[-1].lower()
    if extension not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"File type not allowed. Allowed: {settings.ALLOWED_EXTENSIONS}"
        )
    
    # Read file content
    try:
        content = await file.read()
        
        # Check file size
        if len(content) > settings.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE // (1024*2024)}MB"
            )
        
        # Process image with skip_postprocessing option
        pipeline = get_pipeline()
        result = pipeline.process_image_bytes(content, skip_postprocessing=skip_postprocessing)
        
        return AnalysisResponse(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.get("/api/materials", response_model=List[MaterialInfo])
async def get_materials():
    """Get list of detectable materials with their grade definitions."""
    materials = []
    
    for material_name, grades in GRADE_DEFINITIONS.items():
        materials.append(MaterialInfo(
            name=material_name,
            grades=grades
        ))
    
    return materials


@app.get("/api/grades/{material}")
async def get_material_grades(material: str):
    """Get grade definitions for a specific material type."""
    material = material.lower()
    
    if material not in GRADE_DEFINITIONS:
        raise HTTPException(
            status_code=404,
            detail=f"Material '{material}' not found. Available: {list(GRADE_DEFINITIONS.keys())}"
        )
    
    return {
        "material": material,
        "grades": GRADE_DEFINITIONS[material]
    }


@app.get("/api/waste-classes")
async def get_waste_classes():
    """Get list of waste classes that can be detected."""
    return {
        "classes": list(WASTE_CLASSES.values()),
        "count": len(WASTE_CLASSES)
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
