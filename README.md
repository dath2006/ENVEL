# C&D Waste Classification System

AI-powered Construction & Demolition waste classification with grade-level assessment based on IS standards.

## Features

- **Waste Detection**: Identifies 6 material types (brick, concrete, metal, wood, plastic, other)
- **Grade Assessment**: Visual analysis for quality grading (A/B/C or First/Second/Third class)
- **Reuse Recommendations**: Actions based on grading standards (direct reuse, recycling, disposal)
- **Annotated Output**: Images with bounding boxes and grade labels

## Quick Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ENVEL
```

### 2. Set Up Main Application

```bash
# Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Download YOLO Model

Download the YOLO model from [Google Drive](https://drive.google.com/drive/folders/1eCqkJjG8OUFVXxF35StelVtyYU0ZA1Ai?usp=drive_link) and copy it into the `model` folder.

### 4. Set Up SAM2-Adapter-CDW

Open a **new terminal** and run:

```bash
cd SAM2-Adapter-CDW

# Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Download the SAM2 model from the [Google Drive link](https://drive.google.com/drive/folders/1eCqkJjG8OUFVXxF35StelVtyYU0ZA1Ai?usp=drive_link) and copy the `.pth` model file into the `SAM2-Adapter-CDW` directory.

### 5. Run the Server

Go back to the **main terminal** (with the main venv activated):

```bash
uvicorn app.main:app --reload
```

### 6. Open in Browser

Navigate to http://localhost:8000

---

## Project Structure

```
ENVEL/
├── app/
│   └── main.py              # FastAPI application
├── ml/
│   ├── models/
│   │   ├── waste_detector.py    # YOLOv8 detection
│   │   └── grade_classifier.py  # Visual grade assessment
│   └── inference/
│       └── pipeline.py      # End-to-end processing
├── frontend/
│   ├── index.html           # Web interface
│   ├── styles.css           # Dark theme styling
│   └── app.js               # Client-side logic
├── config/
│   └── settings.py          # Configuration & grading rules
├── model/                   # YOLO model folder
├── SAM2-Adapter-CDW/        # SAM2 adapter module
├── requirements.txt
└── README.md
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/api/analyze` | POST | Upload and analyze image |
| `/api/materials` | GET | List materials with grades |
| `/api/grades/{material}` | GET | Get grade info for material |
| `/api/health` | GET | Health check |

## Grading Standards

Based on IS 1077, AASHTO, and industry practices:

| Grade | Description | Action |
|-------|-------------|--------|
| **A / First Class** | Sharp edges, uniform color, minimal damage | Direct Reuse |
| **B / Second Class** | Minor imperfections, acceptable condition | Reuse with Treatment |
| **C / Third Class** | Significant damage, degradation | Recycling Required |

## License

MIT
