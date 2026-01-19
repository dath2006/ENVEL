// ENVEL Waste Dashboard Logic

const API_URL = "http://127.0.0.1:8000";
let currentData = null;
let currentZoom = 1;

// DOM Elements
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const mainImage = document.getElementById('mainImage');
const canvasContainer = document.getElementById('canvasContainer');
const loadingSpinner = document.getElementById('loadingSpinner');
const fileNameDisplay = document.getElementById('fileName');
const emptyState = document.getElementById('emptyState');
const detailsContent = document.getElementById('detailsContent');
const maskGallery = document.getElementById('maskGallery');
const totalItemsDisplay = document.getElementById('totalItems');
const reuseBar = document.getElementById('reuseBar');
const recycleBar = document.getElementById('recycleBar');
const disposalBar = document.getElementById('disposalBar');
const selectedMaskPanel = document.getElementById('selectedMaskPanel');
const selectedCropImage = document.getElementById('selectedCropImage');
const selectedCropInfo = document.getElementById('selectedCropInfo');

// Initialize Chart.js
let gradeChart = null;

document.addEventListener('DOMContentLoaded', () => {
    initChart();
});

// --- Event Listeners ---

// Fix: Direct click handler for the file input trigger
dropZone.onclick = () => {
    fileInput.click();
};

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = 'var(--primary-bright)';
});

dropZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = 'rgba(255, 255, 255, 0.1)';
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = 'rgba(255, 255, 255, 0.1)';
    
    if (e.dataTransfer.files.length > 0) {
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

analyzeBtn.addEventListener('click', analyzeImage);

// Zoom Controls
document.getElementById('zoomIn').addEventListener('click', () => {
    currentZoom += 0.1;
    updateZoom();
});

document.getElementById('zoomOut').addEventListener('click', () => {
    if (currentZoom > 0.1) currentZoom -= 0.1;
    updateZoom();
});

document.getElementById('resetView').addEventListener('click', () => {
    currentZoom = 1;
    updateZoom();
});

function updateZoom() {
    mainImage.style.transform = `scale(${currentZoom})`;
}

// --- Core Logic ---

function handleFileSelect(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file (JPG, PNG).');
        return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        mainImage.src = e.target.result;
        mainImage.classList.remove('d-none');
        emptyState.classList.add('d-none');
        fileNameDisplay.innerText = file.name;
        analyzeBtn.disabled = false;
        
        // Reset old data
        resetInterface();
    };
    reader.readAsDataURL(file);
}

function resetInterface() {
    currentZoom = 1;
    updateZoom();
    maskGallery.innerHTML = '<div class="text-muted small fst-italic mt-4 w-100 text-center">Detected objects will appear here...</div>';
    detailsContent.innerHTML = '<div class="text-center text-muted mt-5"><i class="fas fa-microchip fa-2x mb-3"></i><p>Ready to analyze.</p></div>';
    totalItemsDisplay.innerText = '0';
    updateChart({ A: 0, B: 0, C: 0 });
    updateBars(0, 0, 0);
    selectedMaskPanel.classList.add('d-none');
}

async function analyzeImage() {
    const file = fileInput.files[0] || (dropZone.dataset.file ? JSON.parse(dropZone.dataset.file) : null);
    
    if (!file && !fileInput.files[0]) return; // Handle drag/drop file case properly in a real app
    
    // UI Loading State
    loadingSpinner.classList.remove('d-none');
    mainImage.style.opacity = '0.3';
    analyzeBtn.disabled = true;
    analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Processing...';

    const formData = new FormData();
    formData.append('file', fileInput.files[0]); // Simplified for demo
    
    // Check if skip post-processing is enabled
    const skipPostProcessing = document.getElementById('skipPostProcessing').checked;
    const url = `${API_URL}/api/analyze?skip_postprocessing=${skipPostProcessing}`;

    try {
        const response = await fetch(url, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error("Analysis failed");
        
        const data = await response.json();
        currentData = data;
        
        // Update UI with Results
        renderResults(data);

    } catch (error) {
        console.error(error);
        alert("Error analyzing image. Please check API connection.");
    } finally {
        loadingSpinner.classList.add('d-none');
        mainImage.style.opacity = '1';
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = '<i class="fas fa-microchip me-2"></i>Re-Analyze';
    }
}

function renderResults(data) {
    // 1. Update Main Image
    if (data.annotated_image) {
        mainImage.src = data.annotated_image;
    }
    
    // Show the selected mask panel
    selectedMaskPanel.classList.remove('d-none');

    // 2. Stats & Charts
    totalItemsDisplay.innerText = data.summary.total_items;
    
    const summary = data.summary;
    const total = summary.total_items || 1; // prevent div by zero
    
    // Update simple progress bars
    const reusePct = ((summary.reusable_items / total) * 100).toFixed(0);
    const recyclePct = ((summary.recyclable_items / total) * 100).toFixed(0);
    const wastePct = ((summary.disposal_items / total) * 100).toFixed(0);
    
    reuseBar.style.width = `${reusePct}%`;
    recycleBar.style.width = `${recyclePct}%`;
    disposalBar.style.width = `${wastePct}%`;

    // Count grades for Pie Chart
    const counts = { A: 0, B: 0, C: 0 };
    data.detections.forEach(d => {
        let gradeKey = 'C';
        if (d.grade.includes('A')) gradeKey = 'A';
        else if (d.grade.includes('B')) gradeKey = 'B';
        counts[gradeKey]++;
    });
    updateChart(counts);

    // 3. Populate Mask Gallery
    maskGallery.innerHTML = '';
    data.detections.forEach((det, index) => {
        const card = createMaskCard(det, index);
        maskGallery.appendChild(card);
    });
    
    // Select first item by default
    if (data.detections.length > 0) {
        selectDetection(0);
    }

    // 4. Render Bulk Analysis
    renderBulkAnalysis(data.bulk_analysis);
}

function renderBulkAnalysis(bulk) {
    const card = document.getElementById('bulkAnalysisCard');
    if (!bulk || !bulk.mode) {
        card.classList.add('d-none');
        return;
    }

    card.classList.remove('d-none');
    document.getElementById('bulkDominant').innerText = bulk.dominant_material || 'N/A';
    document.getElementById('bulkPurity').innerText = bulk.purity_percentage ? `${bulk.purity_percentage}%` : 'N/A';
    document.getElementById('bulkD50').innerText = bulk.d50_cm2_median ? `${bulk.d50_cm2_median} cm²` : 'N/A';
    
    const badge = document.getElementById('bulkGradeBadge');
    badge.innerText = bulk.bulk_grade || 'Unknown';
    
    // Colorize badge
    badge.className = 'badge w-100'; // reset
    if (bulk.bulk_grade.includes('A')) badge.classList.add('bg-success');
    else if (bulk.bulk_grade.includes('B')) badge.classList.add('bg-warning');
    else badge.classList.add('bg-danger');
}

function createMaskCard(det, index) {
    const div = document.createElement('div');
    div.className = 'card card-glass mask-card p-2';
    div.dataset.index = index;
    div.onclick = () => selectDetection(index);


    // Determine badge class
    let badgeClass = 'bg-secondary';
    if (det.grade.includes('A')) badgeClass = 'grade-badge-a';
    else if (det.grade.includes('B')) badgeClass = 'grade-badge-b';
    else if (det.grade.includes('C')) badgeClass = 'grade-badge-c';

    // Use crop if available (Backend v2 feature), else placeholder
    const imgSrc = det.crop || 'https://via.placeholder.com/100?text=No+Crop';

    div.innerHTML = `
        <div class="position-relative mb-2">
            <img src="${imgSrc}" class="mask-thumbnail">
            <span class="position-absolute top-0 end-0 badge ${badgeClass} m-1" style="font-size: 0.6rem;">${det.grade.split(' ')[1]}</span>
        </div>
        <div class="lh-1">
            <div class="fw-bold text-truncate small" title="${det.waste_type}">${det.waste_type.toUpperCase()}</div>
            <small class="text-muted" style="font-size: 0.65rem;">Conf: ${(det.detection_confidence * 100).toFixed(0)}%</small>
        </div>
    `;
    return div;
}

function showDetails(det) {
    // Determine color for header
    let colorClass = 'text-white'; // default
    if (det.grade.includes('A')) colorClass = 'text-success';
    else if (det.grade.includes('B')) colorClass = 'text-warning';
    else if (det.grade.includes('C')) colorClass = 'text-danger';

    // Extract Analysis Properties
    // Fix: Backend now returns full analysis object with nested physical_properties
    const analysis = det.analysis && det.analysis.physical_properties ? det.analysis.physical_properties : (det.analysis || {});
    const surf = det.analysis && det.analysis.color_analysis ? det.analysis.color_analysis : {};
    
    // Helper to safety check props
    const getVal = (key, suffix='') => analysis[key] !== undefined ? `${analysis[key]}${suffix}` : 'N/A';
    const getSurf = (key, suffix='') => surf[key] !== undefined ? `${surf[key]}${suffix}` : 'N/A';
    
    // Crack severity badge
    const crackSeverity = analysis.crack_severity || 'none';
    let crackBadgeClass = 'bg-success';
    if (crackSeverity === 'severe') crackBadgeClass = 'bg-danger';
    else if (crackSeverity === 'moderate') crackBadgeClass = 'bg-warning';
    else if (crackSeverity === 'minor') crackBadgeClass = 'bg-info';
    
    const html = `
        <div class="mb-4">
            <div class="d-flex justify-content-between align-items-start mb-2">
                <div>
                    <h5 class="fw-bold mb-0 text-uppercase">${det.waste_type}</h5>
                    <div class="${colorClass} fw-bold small">${det.grade}</div>
                </div>
                <div class="text-end">
                     <span class="badge bg-dark border border-secondary">${getVal('estimated_area_cm2', ' cm²')}</span>
                </div>
            </div>
            
            <div class="card card-glass mb-3">
                <div class="card-body p-2">
                    <div class="small text-muted mb-1 text-uppercase fw-bold" style="font-size:0.65rem">Recommendation</div>
                    <div class="fw-bold text-light">${det.action}</div>
                    <div class="small text-secondary mt-1">${det.description}</div>
                </div>
            </div>

            <h6 class="border-bottom border-secondary border-opacity-25 pb-2 mb-3 mt-4 small fw-bold text-uppercase text-muted">Shape & Structure</h6>
            
            <div class="row g-2 mb-3">
                <div class="col-4">
                    <div class="card card-glass h-100">
                        <div class="card-body p-2 text-center">
                            <div class="fs-4 fw-bold text-primary">${getVal('solidity')}</div>
                            <small class="text-muted">Solidity</small>
                        </div>
                    </div>
                </div>
                <div class="col-4">
                    <div class="card card-glass h-100">
                        <div class="card-body p-2 text-center">
                             <div class="fs-4 fw-bold text-info">${getVal('edge_intactness')}</div>
                             <small class="text-muted">Edge Score</small>
                        </div>
                    </div>
                </div>
                <div class="col-4">
                    <div class="card card-glass h-100">
                        <div class="card-body p-2 text-center">
                             <div class="fs-4 fw-bold text-warning">${getVal('compact_ratio')}</div>
                             <small class="text-muted">Compact</small>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Crack Detection Alert -->
            ${analysis.has_cracks ? `
            <div class="alert alert-${crackSeverity === 'severe' ? 'danger' : crackSeverity === 'moderate' ? 'warning' : 'info'} py-2 px-3 small mb-3">
                <i class="fas fa-exclamation-triangle me-2"></i>
                <strong>Cracks Detected:</strong> ${crackSeverity} (${analysis.crack_count || 0} lines)
            </div>
            ` : ''}

            <!-- Detailed Metrics List -->
            <ul class="list-group list-group-flush small bg-transparent">
                <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0">
                    <span>Rectangularity</span>
                    <span class="font-monospace">${getVal('rectangularity')}</span>
                </li>
                 <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0">
                    <span>Convexity</span>
                    <span class="font-monospace">${getVal('convexity')}</span>
                </li>
                 <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0">
                    <span>Aspect Ratio</span>
                    <span class="font-monospace">${getVal('aspect_ratio')}</span>
                </li>
            </ul>
            
            <h6 class="border-bottom border-secondary border-opacity-25 pb-2 mb-3 mt-4 small fw-bold text-uppercase text-muted">Surface Analysis</h6>
            
            <ul class="list-group list-group-flush small bg-transparent">
                 <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0">
                    <span>Surface Quality</span>
                    <span class="font-monospace">${getSurf('surface_quality')}</span>
                </li>
                 <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0">
                    <span>Texture Score</span>
                    <span class="font-monospace">${getSurf('texture_score')}</span>
                </li>
                 <li class="list-group-item bg-transparent text-light d-flex justify-content-between px-0">
                    <span>Contamination</span>
                    <span class="badge ${getSurf('contamination_level') === 'low' ? 'bg-success' : getSurf('contamination_level') === 'medium' ? 'bg-warning' : 'bg-danger'}">${getSurf('contamination_level')}</span>
                </li>
            </ul>
        </div>
    `;
    
    detailsContent.innerHTML = html;
}

function initChart() {
    const ctx = document.getElementById('gradeChart').getContext('2d');
    gradeChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Grade A', 'Grade B', 'Grade C'],
            datasets: [{
                data: [0, 0, 0],
                backgroundColor: [
                    '#15803d', // Green
                    '#b45309', // Amber
                    '#b91c1c'  // Red
                ],
                borderWidth: 0,
                hoverOffset: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '70%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#94a3b8',
                        usePointStyle: true,
                        boxWidth: 8,
                        font: { size: 10 }
                    }
                }
            }
        }
    });
}

function updateChart(counts) {
    if (!gradeChart) return;
    gradeChart.data.datasets[0].data = [counts.A, counts.B, counts.C];
    gradeChart.update();
}

function updateBars(a, b, c) {
    // Implemented inline in renderResults for simplicity
}

// --- Selection Functions ---

function selectDetection(index) {
    if (!currentData || !currentData.detections[index]) return;
    
    const det = currentData.detections[index];
    
    // Update active card in mask gallery
    document.querySelectorAll('.mask-card').forEach((c, i) => {
        c.classList.toggle('active', i === index);
    });
    
    // Get visualizations
    const vis = det.visualizations || {};
    const hasVis = Object.keys(vis).length > 0;
    
    // Build visualization tabs HTML
    let visTabsHtml = '';
    let visContentHtml = '';
    
    if (hasVis) {
        const visTypes = [
            { key: 'mask_overlay', label: 'Mask', icon: 'fa-mask' },
            { key: 'edge_contours', label: 'Edges', icon: 'fa-draw-polygon' },
            { key: 'crack_detection', label: 'Cracks', icon: 'fa-bolt' },
            { key: 'texture_map', label: 'Texture', icon: 'fa-layer-group' },
            { key: 'color_uniformity', label: 'Color', icon: 'fa-palette' }
        ];
        
        // Tabs
        visTabsHtml = `
            <div class="vis-tabs d-flex gap-1 mb-2 flex-wrap">
                <button class="vis-tab active btn btn-sm btn-outline-light" data-vis="crop">
                    <i class="fas fa-image me-1"></i><span class="d-none d-md-inline">Original</span>
                </button>
                ${visTypes.filter(v => vis[v.key]).map(v => `
                    <button class="vis-tab btn btn-sm btn-outline-light" data-vis="${v.key}">
                        <i class="fas ${v.icon} me-1"></i><span class="d-none d-md-inline">${v.label}</span>
                    </button>
                `).join('')}
            </div>
        `;
        
        // Content (all start hidden except crop)
        visContentHtml = `
            <div class="vis-content" data-content="crop" style="display: block;">
                <img src="${det.crop}" class="vis-image img-fluid rounded" alt="Original">
            </div>
            ${visTypes.filter(v => vis[v.key]).map(v => `
                <div class="vis-content" data-content="${v.key}" style="display: none;">
                    <img src="${vis[v.key]}" class="vis-image img-fluid rounded" alt="${v.label}">
                </div>
            `).join('')}
        `;
    } else {
        // No visualizations, just show crop
        visContentHtml = `
            <div class="vis-content" data-content="crop">
                <img src="${det.crop || ''}" class="vis-image img-fluid rounded" alt="Crop">
            </div>
        `;
    }
    
    // Update selected mask preview panel with tabs
    selectedCropImage.style.display = 'none'; // Hide old image
    
    // Determine color based on grade
    let colorClass = 'text-light';
    if (det.grade.includes('A')) colorClass = 'text-success';
    else if (det.grade.includes('B')) colorClass = 'text-warning';
    else if (det.grade.includes('C')) colorClass = 'text-danger';
    
    selectedCropInfo.innerHTML = `
        <div class="fw-bold text-uppercase ${colorClass}">${det.waste_type}</div>
        <div class="small">${det.grade}</div>
        <div class="small text-muted mt-1">Conf: ${(det.detection_confidence * 100).toFixed(0)}%</div>
        <div class="mt-3">
            ${visTabsHtml}
            <div class="vis-container position-relative">
                ${visContentHtml}
            </div>
        </div>
    `;
    
    // Add tab click handlers
    selectedCropInfo.querySelectorAll('.vis-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            const visKey = tab.dataset.vis;
            
            // Update active tab
            selectedCropInfo.querySelectorAll('.vis-tab').forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            
            // Show corresponding content
            selectedCropInfo.querySelectorAll('.vis-content').forEach(c => {
                c.style.display = c.dataset.content === visKey ? 'block' : 'none';
            });
        });
    });
    
    // Update details panel
    showDetails(det);
}

// --- Click on Main Image to Select Detection ---

mainImage.addEventListener('click', (e) => {
    if (!currentData || !currentData.detections.length) return;
    
    // Get click position relative to displayed image
    const rect = mainImage.getBoundingClientRect();
    const scaleX = mainImage.naturalWidth / rect.width;
    const scaleY = mainImage.naturalHeight / rect.height;
    
    const clickX = (e.clientX - rect.left) * scaleX;
    const clickY = (e.clientY - rect.top) * scaleY;
    
    // Find which bbox contains this click
    let closestIndex = -1;
    let closestDistance = Infinity;
    
    currentData.detections.forEach((det, index) => {
        const [x1, y1, x2, y2] = det.bbox;
        
        // Check if click is inside bbox
        if (clickX >= x1 && clickX <= x2 && clickY >= y1 && clickY <= y2) {
            // Calculate distance to center for tie-breaking (prefer smaller/closer boxes)
            const centerX = (x1 + x2) / 2;
            const centerY = (y1 + y2) / 2;
            const distance = Math.sqrt(Math.pow(clickX - centerX, 2) + Math.pow(clickY - centerY, 2));
            
            if (distance < closestDistance) {
                closestDistance = distance;
                closestIndex = index;
            }
        }
    });
    
    if (closestIndex >= 0) {
        selectDetection(closestIndex);
        
        // Scroll the mask gallery to show the selected card
        const selectedCard = maskGallery.children[closestIndex];
        if (selectedCard) {
            selectedCard.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
        }
    }
});
