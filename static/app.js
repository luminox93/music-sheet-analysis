const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const statusContainer = document.getElementById('status-container');
const statusText = document.getElementById('status-text');
const elapsedText = document.getElementById('elapsed-text');
const estimateText = document.getElementById('estimate-text');
const metaHeader = document.getElementById('metadata-header');
const metadataList = document.getElementById('metadata-list');
const previewContainer = document.getElementById('preview-container');
const analysisView = document.getElementById('segmented-view');
const pdfViewContainer = document.getElementById('pdf-view-container');

let loadingTimer = null;

pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/2.16.105/pdf.worker.min.js';

const META_LABELS = {
    engine: '분석 엔진',
    pages: '페이지',
    systems: '시스템',
    notes: '음표',
    rests: '쉼표',
    clefs: '음자리표',
    accidentals: '임시표',
    key_signatures: '조표',
    barlines: '마디선',
    chords: '코드',
    time_signature: '박자',
};

const TYPE_LABELS = {
    barline: 'Barline',
    chord: 'Chord',
    time_signature: 'Time Signature',
    clef: 'Clef',
    rest: 'Rest',
    note: 'Note',
    accidental: 'Accidental',
    key_signature: 'Key Signature',
};

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', (event) => {
    event.preventDefault();
    dropZone.classList.add('dragging');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragging'));
dropZone.addEventListener('drop', (event) => {
    event.preventDefault();
    dropZone.classList.remove('dragging');
    if (event.dataTransfer.files.length > 0) {
        handleFileUpload(event.dataTransfer.files[0]);
    }
});
fileInput.addEventListener('change', (event) => {
    if (event.target.files.length > 0) {
        handleFileUpload(event.target.files[0]);
    }
});

async function handleFileUpload(file) {
    const formData = new FormData();
    formData.append('file', file);
    const estimatedSeconds = await estimateDurationSeconds(file);

    dropZone.classList.add('hidden');
    statusContainer.classList.remove('hidden');
    previewContainer.classList.add('hidden');
    metaHeader.classList.add('hidden');
    metadataList.innerHTML = '';
    analysisView.innerHTML = '';
    pdfViewContainer.innerHTML = '';
    statusText.innerText = 'OMR로 악보 구조와 기호를 분석 중...';
    startLoadingTimer(estimatedSeconds);

    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData,
        });
        const data = await response.json();
        if (!response.ok || (data.message && data.message.startsWith('Analysis failed'))) {
            throw new Error(data.message || 'Analysis failed');
        }
        const items = data.result || [];
        const systems = data.systems || [];
        const measures = data.measures || [];

        renderMetadata(data.metadata || {});
        await renderOriginalScore(file, items, systems, measures);
        renderMeasurePanels(measures);
        stopLoadingTimer();
        previewContainer.classList.remove('hidden');
        statusContainer.classList.add('hidden');
    } catch (error) {
        stopLoadingTimer();
        statusText.innerText = `서버 연결 실패: ${error.message}`;
    }
}

async function estimateDurationSeconds(file) {
    const sizeMB = file.size / (1024 * 1024);

    if (file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf')) {
        try {
            const arrayBuffer = await file.arrayBuffer();
            const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
            const base = 20;
            const perPage = 22;
            const bySize = Math.round(sizeMB * 8);
            return Math.max(25, base + (pdf.numPages * perPage) + bySize);
        } catch (error) {
            return Math.max(35, 30 + Math.round(sizeMB * 10));
        }
    }

    return Math.max(18, 16 + Math.round(sizeMB * 9));
}

function startLoadingTimer(estimatedSeconds) {
    stopLoadingTimer();

    const startedAt = Date.now();
    elapsedText.innerText = '경과 00:00';
    estimateText.innerText = `예상 ${formatSeconds(estimatedSeconds)}`;

    loadingTimer = window.setInterval(() => {
        const elapsedSeconds = Math.floor((Date.now() - startedAt) / 1000);
        elapsedText.innerText = `경과 ${formatSeconds(elapsedSeconds)}`;

        if (elapsedSeconds > estimatedSeconds) {
            estimateText.innerText = `예상 ${formatSeconds(estimatedSeconds)}+`;
        }
    }, 1000);
}

function stopLoadingTimer() {
    if (loadingTimer !== null) {
        window.clearInterval(loadingTimer);
        loadingTimer = null;
    }
}

function formatSeconds(totalSeconds) {
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

function renderMetadata(metadata) {
    metadataList.innerHTML = '';
    const entries = Object.entries(metadata);
    if (!entries.length) {
        metaHeader.classList.add('hidden');
        return;
    }

    entries.forEach(([key, value]) => {
        const item = document.createElement('div');
        item.className = 'meta-item';

        const label = document.createElement('span');
        label.innerText = META_LABELS[key] || key;
        item.appendChild(label);

        const strong = document.createElement('strong');
        strong.innerText = value || 'Unknown';
        item.appendChild(strong);

        metadataList.appendChild(item);
    });

    metaHeader.classList.remove('hidden');
}

async function renderOriginalScore(file, items, systems, measures) {
    pdfViewContainer.innerHTML = '';

    if (file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf')) {
        const arrayBuffer = await file.arrayBuffer();
        const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;

        for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
            const page = await pdf.getPage(pageNumber);
            const viewport = page.getViewport({ scale: 1.2 });
            const canvas = document.createElement('canvas');
            canvas.className = 'score-page';
            const context = canvas.getContext('2d');
            canvas.width = viewport.width;
            canvas.height = viewport.height;
            await page.render({ canvasContext: context, viewport }).promise;

            const wrapper = buildScoreFrame(`Page ${pageNumber}`);
            const stage = wrapper.querySelector('.score-stage');
            stage.appendChild(canvas);
            renderOverlay(
                stage,
                items.filter((item) => item.page === pageNumber),
                systems.filter((item) => item.page === pageNumber),
                measures.filter((item) => item.page === pageNumber),
            );
            pdfViewContainer.appendChild(wrapper);
        }
        return;
    }

    const wrapper = buildScoreFrame('Image');
    const stage = wrapper.querySelector('.score-stage');
    const img = document.createElement('img');
    img.className = 'score-page';
    img.src = URL.createObjectURL(file);
    img.alt = 'Uploaded score';
    stage.appendChild(img);
    pdfViewContainer.appendChild(wrapper);

    await new Promise((resolve) => {
        img.onload = resolve;
        if (img.complete) {
            resolve();
        }
    });

    renderOverlay(stage, items, systems, measures);
}

function buildScoreFrame(title) {
    const wrapper = document.createElement('div');
    wrapper.className = 'score-frame';

    const label = document.createElement('div');
    label.className = 'score-label';
    label.innerText = title;
    wrapper.appendChild(label);

    const stage = document.createElement('div');
    stage.className = 'score-stage';
    wrapper.appendChild(stage);

    return wrapper;
}

function renderOverlay(stage, items, systems, measures) {
    const overlay = document.createElement('div');
    overlay.className = 'score-overlay';

    items.forEach((item) => {
        overlay.appendChild(createOverlayMarker(item));
    });

    stage.appendChild(overlay);
}

function createOverlayMarker(item) {
    const marker = document.createElement('div');
    marker.className = `analysis-marker analysis-marker--${item.type || 'generic'}`;
    marker.style.left = `${item.bbox[0] * 100}%`;
    marker.style.top = `${item.bbox[1] * 100}%`;
    marker.style.width = `${Math.max(item.type === 'barline' ? 0.45 : 0.45, (item.bbox[2] - item.bbox[0]) * 100)}%`;
    marker.style.height = `${Math.max(0.45, (item.bbox[3] - item.bbox[1]) * 100)}%`;
    marker.title = formatOverlayLabel(item);

    const tooltip = document.createElement('div');
    tooltip.className = 'analysis-tooltip';
    tooltip.innerText = formatOverlayLabel(item);
    marker.appendChild(tooltip);

    return marker;
}

function formatOverlayLabel(item) {
    const typeLabel = TYPE_LABELS[item.type] || item.type || 'Unknown';
    if (item.label && item.label !== 'Barline') {
        return `${typeLabel}: ${item.label}`;
    }
    return typeLabel;
}

function renderMeasurePanels(measures) {
    analysisView.innerHTML = '';

    if (!measures.length) {
        const empty = document.createElement('p');
        empty.className = 'empty-state';
        empty.innerText = '시스템별 마디를 만들지 못했습니다. 악보 해상도나 PDF 품질을 확인해보세요.';
        analysisView.appendChild(empty);
        return;
    }

    const grouped = new Map();
    measures
        .slice()
        .sort((a, b) => {
            return (a.page - b.page) || ((a.system || 0) - (b.system || 0)) || (a.index - b.index);
        })
        .forEach((measure) => {
            const key = `${measure.page}-${measure.system || 0}`;
            if (!grouped.has(key)) {
                grouped.set(key, {
                    page: measure.page,
                    system: measure.system || 0,
                    measures: [],
                });
            }
            grouped.get(key).measures.push(measure);
        });

    [...grouped.values()]
        .sort((a, b) => (a.page - b.page) || (a.system - b.system))
        .forEach((group) => {
            const panel = document.createElement('section');
            panel.className = 'analysis-panel';

            const title = document.createElement('div');
            title.className = 'analysis-panel-title';
            title.innerText = group.system ? `Page ${group.page} · System ${group.system}` : `Page ${group.page}`;
            panel.appendChild(title);

            const chips = document.createElement('div');
            chips.className = 'analysis-chip-grid';
            group.measures.forEach((measure) => {
                chips.appendChild(createMeasureCard(measure));
            });
            panel.appendChild(chips);
            analysisView.appendChild(panel);
        });
}

function createMeasureCard(measure) {
    const chip = document.createElement('article');
    chip.className = 'analysis-chip analysis-chip--measure';

    const type = document.createElement('div');
    type.className = 'analysis-chip-type';
    type.innerText = `${measure.index}마디`;
    chip.appendChild(type);

    const value = document.createElement('strong');
    value.className = 'analysis-chip-label';
    value.innerText = measure.chords.length ? measure.chords.join(' · ') : '코드 없음';
    chip.appendChild(value);

    const meta = document.createElement('div');
    meta.className = 'analysis-chip-meta';
    const metaParts = [];
    if (measure.page) {
        metaParts.push(`페이지 ${measure.page}`);
    }
    if (measure.system) {
        metaParts.push(`시스템 ${measure.system}`);
    }
    if (measure.time_signature) {
        metaParts.push(`박자 ${measure.time_signature}`);
    }
    meta.innerText = metaParts.join(' · ') || '위치 기반 마디';
    chip.appendChild(meta);

    return chip;
}
