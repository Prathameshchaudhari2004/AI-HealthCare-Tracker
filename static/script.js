/**
 * AI Healthcare Prediction System — Frontend Logic
 * Handles disease selection, dynamic form generation, API calls, and result display.
 */

const API_BASE = '';
let diseasesData = {};
let currentDisease = null;

// ═══════════════════════════════════════════════════════════
//  Init
// ═══════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    loadDiseases();
    setupFormSubmit();
});

async function loadDiseases() {
    try {
        const res = await fetch(`${API_BASE}/api/diseases`);
        diseasesData = await res.json();

        // Update accuracy badges and feature counts
        for (const [key, info] of Object.entries(diseasesData)) {
            const accEl = document.getElementById(`acc-${key}`);
            if (accEl) accEl.textContent = `${(info.accuracy * 100).toFixed(0)}%`;

            const countEl = document.getElementById(`features-count-${key}`);
            if (countEl) countEl.textContent = info.features.length;
        }

        // Attach click listeners
        document.querySelectorAll('.disease-card').forEach(card => {
            card.addEventListener('click', () => selectDisease(card.dataset.disease));
        });

    } catch (err) {
        console.error('Failed to load disease data:', err);
    }
}

// ═══════════════════════════════════════════════════════════
//  Disease Selection
// ═══════════════════════════════════════════════════════════

function selectDisease(disease) {
    if (!diseasesData[disease]) return;
    currentDisease = disease;

    document.querySelectorAll('.disease-card').forEach(c => c.classList.remove('selected'));
    document.getElementById(`card-${disease}`).classList.add('selected');
    document.getElementById('selected-disease-name').textContent = diseasesData[disease].name || disease;

    buildForm(disease);

    setTimeout(() => {
        document.getElementById('hero').style.display = 'none';
        document.getElementById('disease-selector').style.display = 'none';
        document.getElementById('results-section').style.display = 'none';
        document.getElementById('input-section').style.display = 'block';
        document.getElementById('input-section').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 200);
}

// ═══════════════════════════════════════════════════════════
//  Dynamic Form Builder
// ═══════════════════════════════════════════════════════════

function buildForm(disease) {
    const info = diseasesData[disease];
    const grid = document.getElementById('form-grid');
    grid.innerHTML = '';

    info.features.forEach((feature, idx) => {
        const label = info.feature_labels[feature] || feature;
        const range = info.feature_ranges[feature] || {};
        const group = document.createElement('div');
        group.className = 'form-group';
        group.style.animation = `fadeInUp 0.4s ease-out ${idx * 0.04}s backwards`;

        const isBinary        = range.min === 0 && range.max === 1 && range.step === 1;
        const isSmallCategory = Number.isInteger(range.min) && Number.isInteger(range.max) &&
                                (range.max - range.min) <= 4 && range.step === 1 && !isBinary;

        if (isBinary) {
            const options = getBinaryOptions(feature, label);
            group.innerHTML = `
                <label class="form-label" for="input-${feature}">${label}</label>
                <select class="form-select" id="input-${feature}" name="${feature}" required>
                    ${options.map(o =>
                        `<option value="${o.value}" ${o.value == range.default ? 'selected' : ''}>${o.label}</option>`
                    ).join('')}
                </select>`;

        } else if (isSmallCategory) {
            const options = getCategoricalOptions(feature, label, range);
            group.innerHTML = `
                <label class="form-label" for="input-${feature}">${label}</label>
                <select class="form-select" id="input-${feature}" name="${feature}" required>
                    ${options.map(o =>
                        `<option value="${o.value}" ${o.value == range.default ? 'selected' : ''}>${o.label}</option>`
                    ).join('')}
                </select>`;

        } else {
            group.innerHTML = `
                <label class="form-label" for="input-${feature}">${label}</label>
                <input class="form-input" type="number"
                    id="input-${feature}" name="${feature}"
                    min="${range.min ?? 0}" max="${range.max ?? 9999}"
                    step="${range.step ?? 1}" value="${range.default ?? ''}"
                    placeholder="Enter value" required>
                <div class="form-hint">Range: ${range.min} – ${range.max}</div>`;
        }

        grid.appendChild(group);
    });
}

function getBinaryOptions(feature, label) {
    const f = feature.toLowerCase();
    if (f.includes('gender') || f === 'sex')   return [{ value:0, label:'Female' }, { value:1, label:'Male' }];
    if (f.includes('fbs') || f === 'fasting blood sugar') return [{ value:0, label:'No (≤120 mg/dL)' }, { value:1, label:'Yes (>120 mg/dL)' }];
    if (f.includes('exang') || f === 'exercise angina')   return [{ value:0, label:'No' }, { value:1, label:'Yes' }];
    return [{ value:0, label:'No (0)' }, { value:1, label:'Yes (1)' }];
}
    if (f.includes('exang'))                    return [{ value:0, label:'No' }, { value:1, label:'Yes' }];
    return [{ value:0, label:'No (0)' }, { value:1, label:'Yes (1)' }];
}

function getCategoricalOptions(feature, label, range) {
    const f = feature.toLowerCase();
    // AntiGravity column names
    if (f === 'cp') return [
        { value:0, label:'0 — Typical Angina' },
        { value:1, label:'1 — Atypical Angina' },
        { value:2, label:'2 — Non-anginal Pain' },
        { value:3, label:'3 — Asymptomatic' }
    ];
    if (f === 'restecg') return [
        { value:0, label:'0 — Normal' },
        { value:1, label:'1 — ST-T Wave Abnormality' },
        { value:2, label:'2 — LV Hypertrophy' }
    ];
    if (f === 'slope') return [
        { value:0, label:'0 — Upsloping' },
        { value:1, label:'1 — Flat' },
        { value:2, label:'2 — Downsloping' }
    ];
    if (f === 'thal') return [
        { value:0, label:'0 — Normal' },
        { value:1, label:'1 — Fixed Defect' },
        { value:2, label:'2 — Reversible Defect' },
        { value:3, label:'3 — Thalassemia' }
    ];
    // Your dataset column names
    if (f === 'chest pain type') return [
        { value:0, label:'0 — Typical Angina' },
        { value:1, label:'1 — Atypical Angina' },
        { value:2, label:'2 — Non-anginal Pain' },
        { value:3, label:'3 — Asymptomatic' }
    ];
    if (f === 'resting ecg') return [
        { value:0, label:'0 — Normal' },
        { value:1, label:'1 — ST-T Wave Abnormality' },
        { value:2, label:'2 — LV Hypertrophy' }
    ];
    if (f === 'st slope') return [
        { value:0, label:'0 — Downsloping' },
        { value:1, label:'1 — Flat' },
        { value:2, label:'2 — Upsloping' }
    ];
    const opts = [];
    for (let i = range.min; i <= range.max; i++) opts.push({ value:i, label:`${i}` });
    return opts;
}

// ═══════════════════════════════════════════════════════════
//  Form Submit & Prediction
// ═══════════════════════════════════════════════════════════

function setupFormSubmit() {
    document.getElementById('prediction-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        await makePrediction();
    });
}

async function makePrediction() {
    if (!currentDisease) return;

    const btn      = document.getElementById('predict-btn');
    const btnText  = btn.querySelector('.btn-text');
    const btnLoader= btn.querySelector('.btn-loader');

    btnText.style.display  = 'none';
    btnLoader.style.display= 'flex';
    btn.disabled = true;

    const info   = diseasesData[currentDisease];
    const inputs = {};
    info.features.forEach(f => {
        const el = document.getElementById(`input-${f}`);
        inputs[f] = parseFloat(el.value);
    });

    try {
        const res = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ disease: currentDisease, inputs })
        });
        const result = await res.json();

        if (result.success) {
            displayResults(result);
        } else {
            showToast('Prediction error: ' + (result.error || 'Unknown error'));
        }
    } catch (err) {
        console.error('Prediction failed:', err);
        showToast('Could not connect to server. Make sure app.py is running on port 5000.');
    } finally {
        btnText.style.display  = 'inline';
        btnLoader.style.display= 'none';
        btn.disabled = false;
    }
}

// ═══════════════════════════════════════════════════════════
//  Display Results
// ═══════════════════════════════════════════════════════════

function displayResults(result) {
    document.getElementById('input-section').style.display   = 'none';
    document.getElementById('results-section').style.display = 'block';
    document.getElementById('results-section').scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Title & icon
    const titleEl  = document.getElementById('result-title');
    const subtitleEl = document.getElementById('result-subtitle');
    const iconPos  = document.getElementById('result-icon-positive');
    const iconNeg  = document.getElementById('result-icon-negative');

    titleEl.textContent = result.label;

    if (result.has_disease) {
        titleEl.className    = 'result-title positive';
        subtitleEl.textContent = `Our analysis indicates a ${result.risk_level.toLowerCase()} risk level for ${result.disease}.`;
        iconPos.style.display = 'inline-block';
        iconNeg.style.display = 'none';
    } else {
        titleEl.className    = 'result-title negative';
        subtitleEl.textContent = `Great news — the analysis shows low risk indicators for ${result.disease}.`;
        iconPos.style.display = 'none';
        iconNeg.style.display = 'inline-block';
    }

    // Gauge
    const gaugeValueEl = document.getElementById('gauge-value');
    const gaugeFill    = document.getElementById('gauge-fill');
    const MAX_DASH = 276.5;
    const targetDash = (result.disease_probability / 100) * MAX_DASH;

    gaugeFill.style.transition = 'none';
    gaugeFill.setAttribute('stroke-dasharray', `0 ${MAX_DASH}`);
    setTimeout(() => {
        gaugeFill.style.transition = 'stroke-dasharray 1.6s cubic-bezier(0.4,0,0.2,1)';
        gaugeFill.setAttribute('stroke-dasharray', `${targetDash} ${MAX_DASH}`);
    }, 120);

    animateCounter(gaugeValueEl, 0, result.disease_probability, 1600,
                   v => `${(Math.round(v * 10) / 10).toFixed(1)}%`);

    // Risk badge
    document.getElementById('risk-dot').style.background = result.risk_color;
    document.getElementById('risk-text').textContent      = `${result.risk_level} Risk`;
    document.getElementById('risk-text').style.color      = result.risk_color;

    // Probability bars
    document.getElementById('prob-disease').textContent = `${result.disease_probability}%`;
    document.getElementById('prob-healthy').textContent = `${result.no_disease_probability}%`;

    const barD = document.getElementById('prob-bar-disease');
    const barH = document.getElementById('prob-bar-healthy');
    barD.style.width = '0%'; barH.style.width = '0%';
    setTimeout(() => {
        barD.style.width = `${result.disease_probability}%`;
        barH.style.width = `${result.no_disease_probability}%`;
    }, 200);

    // Timeline
    document.getElementById('timeline-value').textContent = result.timeline;

    // Lists
    document.getElementById('risk-factors-list').innerHTML =
        result.risk_factors.map(f => `<li>${f}</li>`).join('');
    document.getElementById('prevention-list').innerHTML =
        result.prevention_tips.map(t => `<li>${t}</li>`).join('');

    // Accuracy
    document.getElementById('result-accuracy').textContent =
        `${(result.model_accuracy * 100).toFixed(0)}%`;
}

// ═══════════════════════════════════════════════════════════
//  Utilities
// ═══════════════════════════════════════════════════════════

function animateCounter(el, start, end, duration, formatter) {
    const startTime = performance.now();
    const fmt = formatter || (v => `${Math.round(v)}`);
    function step(now) {
        const elapsed  = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased    = 1 - Math.pow(1 - progress, 3);
        el.textContent = fmt(start + (end - start) * eased);
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}

function showToast(message) {
    // Simple alert fallback — could be upgraded to a toast notification
    alert(message);
}

// ═══════════════════════════════════════════════════════════
//  Navigation
// ═══════════════════════════════════════════════════════════

function goBack() {
    document.getElementById('results-section').style.display = 'none';
    if (currentDisease) {
        document.getElementById('hero').style.display            = 'none';
        document.getElementById('disease-selector').style.display = 'none';
        document.getElementById('input-section').style.display   = 'block';
        document.getElementById('input-section').scrollIntoView({ behavior:'smooth', block:'start' });
    } else {
        showDiseaseSelector();
    }
}

function showDiseaseSelector() {
    currentDisease = null;
    document.getElementById('results-section').style.display   = 'none';
    document.getElementById('input-section').style.display     = 'none';
    document.getElementById('hero').style.display              = 'block';
    document.getElementById('disease-selector').style.display  = 'block';
    document.querySelectorAll('.disease-card').forEach(c => c.classList.remove('selected'));
    window.scrollTo({ top:0, behavior:'smooth' });
}

function resetForm() {
    if (!currentDisease || !diseasesData[currentDisease]) return;
    const info = diseasesData[currentDisease];
    info.features.forEach(feature => {
        const el = document.getElementById(`input-${feature}`);
        if (el) {
            const range = info.feature_ranges[feature] || {};
            el.value = range.default ?? '';
        }
    });
}
