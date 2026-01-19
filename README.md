# C&D Waste Classification System

AI-powered Construction & Demolition waste classification with grade-level assessment based on IS standards.

## Features

- **Waste Detection**: Identifies 6 material types (brick, concrete, metal, wood, plastic, other)
- **Grade Assessment**: Visual analysis for quality grading (A/B/C or First/Second/Third class)
- **Reuse Recommendations**: Actions based on grading standards (direct reuse, recycling, disposal)
- **Annotated Output**: Images with bounding boxes and grade labels

## Quick Start

### 1. Install Dependencies

```bash
cd d:\ENVEL
pip install -r requirements.txt
```

### 2. Run the Server

```bash
cd d:\ENVEL
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Open in Browser

Navigate to http://localhost:8000

## Project Structure

```
d:/ENVEL/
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
