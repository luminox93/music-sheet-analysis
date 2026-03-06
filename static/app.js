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
const layerControls = document.getElementById('layer-controls');

let loadingTimer = null;
let activeUploadToken = 0;
let currentAnalysisSnapshot = null;

const FILTER_DEFINITIONS = [
    { key: 'system', label: '시스템' },
    { key: 'measure', label: '마디' },
    { key: 'chord', label: '코드' },
    { key: 'time_signature', label: '박자' },
    { key: 'clef', label: '음자리표' },
    { key: 'key_signature', label: '조표' },
    { key: 'accidental', label: '임시표' },
    { key: 'note', label: '음표' },
    { key: 'rest', label: '쉼표' },
    { key: 'barline', label: '마디선' },
];
const activeLayerTypes = new Set(FILTER_DEFINITIONS.map((item) => item.key));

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
    measure: 'Measure',
    system: 'System',
};

const DETAIL_LABELS = {
    pitch: 'Pitch',
    has_dot: 'Dot',
    stem_up: 'Stem Up',
    stem_right: 'Stem Right',
    staff_line_pos: 'Staff Line',
    note_group_id: 'Note Group',
    accidental: 'Accidental',
    note_id: 'Note Id',
    is_key: 'Key Sign',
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

initializeLayerControls();

async function handleFileUpload(file) {
    const uploadToken = ++activeUploadToken;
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
    currentAnalysisSnapshot = null;
    statusText.innerText = '업로드 완료. OMR로 악보 기호를 분석하는 중...';
    startLoadingTimer(estimatedSeconds);

    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData,
        });
        const data = await response.json();
        if (!response.ok || data.status === 'failed') {
            throw new Error(data.error || data.message || 'Analysis failed');
        }
        if (uploadToken !== activeUploadToken) {
            return;
        }
        await pollTaskStatus(data.task_id, file, uploadToken);
    } catch (error) {
        stopLoadingTimer();
        statusText.innerText = `서버 연결 실패: ${error.message}`;
    }
}

async function pollTaskStatus(taskId, file, uploadToken) {
    let lastRenderedRevision = -1;

    while (uploadToken === activeUploadToken) {
        const response = await fetch(`/status/${taskId}`);
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || 'Status fetch failed');
        }
        if (uploadToken !== activeUploadToken) {
            return;
        }

        statusText.innerText = data.message || '악보를 분석 중...';

        if (typeof data.revision === 'number' && data.revision !== lastRenderedRevision && hasRenderableData(data)) {
            await renderAnalysisSnapshot(file, data);
            lastRenderedRevision = data.revision;
        }

        if (data.status === 'completed') {
            stopLoadingTimer();
            previewContainer.classList.remove('hidden');
            if (data.stage === 'completed') {
                statusContainer.classList.add('hidden');
            } else {
                statusContainer.classList.remove('hidden');
            }
            return;
        }

        if (data.status === 'failed') {
            stopLoadingTimer();
            statusText.innerText = `분석 실패: ${data.error || data.message || 'Unknown error'}`;
            return;
        }

        await wait(1200);
    }
}

async function renderAnalysisSnapshot(file, data) {
    const items = data.result || [];
    const systems = data.systems || [];
    const measures = data.measures || [];

    renderMetadata(data.metadata || {});
    currentAnalysisSnapshot = { file, items, systems, measures };
    await renderOriginalScore(file);
    renderFilteredAnalysis();
    previewContainer.classList.remove('hidden');
}

function wait(milliseconds) {
    return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

function hasRenderableData(data) {
    return Boolean(
        (data.result && data.result.length)
        || (data.systems && data.systems.length)
        || (data.measures && data.measures.length),
    );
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

async function renderOriginalScore(file) {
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
            stage.dataset.pageNumber = String(pageNumber);
            stage.appendChild(canvas);
            pdfViewContainer.appendChild(wrapper);
        }
        return;
    }

    const wrapper = buildScoreFrame('Image');
    const stage = wrapper.querySelector('.score-stage');
    stage.dataset.pageNumber = '1';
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
}

function renderFilteredAnalysis() {
    if (!currentAnalysisSnapshot) {
        return;
    }

    const { items, systems, measures } = filterSnapshot(currentAnalysisSnapshot);
    renderOverlaysForCurrentPages(items, systems, measures);
    renderAnalysisPanels(items, systems, measures);
}

function filterSnapshot(snapshot) {
    return {
        items: snapshot.items.filter((item) => activeLayerTypes.has(item.type)),
        systems: activeLayerTypes.has('system') ? snapshot.systems : [],
        measures: activeLayerTypes.has('measure') ? snapshot.measures : [],
    };
}

function renderOverlaysForCurrentPages(items, systems, measures) {
    document.querySelectorAll('.score-stage').forEach((stage) => {
        stage.querySelector('.score-overlay')?.remove();
        const pageNumber = Number(stage.dataset.pageNumber || '1');
        renderOverlay(
            stage,
            items.filter((item) => item.page === pageNumber),
            systems.filter((system) => system.page === pageNumber),
            measures.filter((measure) => measure.page === pageNumber),
        );
    });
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

    systems.forEach((system) => {
        overlay.appendChild(createOverlayMarker({
            ...system,
            type: 'system',
            label: `System ${system.system}`,
            details: {
                track_count: String(system.track_count),
            },
        }));
    });

    measures.forEach((measure) => {
        overlay.appendChild(createOverlayMarker({
            ...measure,
            type: 'measure',
            label: `Measure ${measure.index}`,
            details: {
                chords: measure.chords.length ? measure.chords.join(', ') : 'none',
                time_signature: measure.time_signature || 'unknown',
            },
            track: null,
            group: null,
        }));
    });

    items.forEach((item) => {
        overlay.appendChild(createOverlayMarker(item));
    });

    stage.appendChild(overlay);
}

function createOverlayMarker(item) {
    const marker = document.createElement('div');
    marker.className = `analysis-marker analysis-marker--${item.type || 'generic'}`;
    if (item.type === 'chord') {
        marker.classList.add('analysis-marker--clickable');
        marker.tabIndex = 0;
    }
    marker.style.left = `${item.bbox[0] * 100}%`;
    marker.style.top = `${item.bbox[1] * 100}%`;
    marker.style.width = `${Math.max(item.type === 'barline' ? 0.3 : 0.55, (item.bbox[2] - item.bbox[0]) * 100)}%`;
    marker.style.height = `${Math.max(0.55, (item.bbox[3] - item.bbox[1]) * 100)}%`;
    marker.title = buildOverlayLines(item).join(' | ');

    const tooltip = createTooltip(item);
    marker.appendChild(tooltip);

    if (item.type === 'chord' && item.label) {
        const label = document.createElement('div');
        label.className = 'analysis-inline-label';
        label.innerText = item.label;
        marker.appendChild(label);
        attachChordInteractions(marker);
    }

    return marker;
}

function attachChordInteractions(marker) {
    const toggleActiveState = () => {
        const overlay = marker.parentElement;
        const isActive = marker.classList.contains('is-active');
        overlay?.querySelectorAll('.analysis-marker--chord.is-active').forEach((node) => {
            if (node !== marker) {
                node.classList.remove('is-active');
            }
        });
        marker.classList.toggle('is-active', !isActive);
    };

    marker.addEventListener('click', (event) => {
        event.stopPropagation();
        toggleActiveState();
    });
    marker.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggleActiveState();
        }
    });
}

function formatOverlayLabel(item) {
    const typeLabel = TYPE_LABELS[item.type] || item.type || 'Unknown';
    const primaryValue = getPrimaryValue(item);
    if (primaryValue) {
        return `${typeLabel}: ${primaryValue}`;
    }
    return typeLabel;
}

function createTooltip(item) {
    const tooltip = document.createElement('div');
    tooltip.className = 'analysis-tooltip';

    buildOverlayLines(item).forEach((line) => {
        const row = document.createElement('div');
        row.innerText = line;
        tooltip.appendChild(row);
    });

    return tooltip;
}

function buildOverlayLines(item) {
    const lines = [formatOverlayLabel(item)];
    const metaParts = [];

    if (item.page) {
        metaParts.push(`Page ${item.page}`);
    }
    if (item.system) {
        metaParts.push(`System ${item.system}`);
    }
    if (item.track !== null && item.track !== undefined) {
        metaParts.push(`Track ${item.track}`);
    }
    if (item.group !== null && item.group !== undefined) {
        metaParts.push(`Group ${item.group}`);
    }
    if (metaParts.length) {
        lines.push(metaParts.join(' · '));
    }

    const detailLines = formatDetailEntries(item.details || {});
    detailLines.forEach((entry) => lines.push(entry));
    lines.push(`BBox ${formatBbox(item.bbox)}`);
    return lines;
}

function getPrimaryValue(item) {
    if (item.type === 'note' && item.details && item.details.pitch) {
        return item.details.pitch;
    }
    return item.label && item.label !== 'Barline' ? item.label : '';
}

function formatDetailEntries(details) {
    return Object.entries(details)
        .filter(([, value]) => value !== null && value !== undefined && value !== '')
        .map(([key, value]) => `${DETAIL_LABELS[key] || humanizeKey(key)}: ${value}`);
}

function formatBbox(bbox) {
    if (!bbox || bbox.length !== 4) {
        return '-';
    }
    return bbox.map((value) => Number(value).toFixed(3)).join(', ');
}

function humanizeKey(key) {
    return key.replace(/_/g, ' ').replace(/\b\w/g, (char) => char.toUpperCase());
}

function renderAnalysisPanels(items, systems, measures) {
    analysisView.innerHTML = '';

    if (!items.length && !systems.length && !measures.length) {
        const empty = document.createElement('p');
        empty.className = 'empty-state';
        empty.innerText = 'OMR 결과를 표시할 항목이 없습니다. 악보 품질이나 PDF 페이지 상태를 확인해보세요.';
        analysisView.appendChild(empty);
        return;
    }

    const grouped = new Map();
    const registerGroup = (page, system) => {
        const key = `${page || 0}-${system || 0}`;
        if (!grouped.has(key)) {
            grouped.set(key, {
                page: page || 0,
                system: system || 0,
                items: [],
                systems: [],
                measures: [],
            });
        }
        return grouped.get(key);
    };

    systems.forEach((system) => {
        registerGroup(system.page, system.system).systems.push(system);
    });
    measures.forEach((measure) => {
        registerGroup(measure.page, measure.system).measures.push(measure);
    });
    items.forEach((item) => {
        registerGroup(item.page, item.system || 0).items.push(item);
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

            if (group.systems.length) {
                panel.appendChild(buildPanelSection('Systems', group.systems.map((system) => createSystemCard(system))));
            }
            if (group.measures.length) {
                panel.appendChild(buildPanelSection('Measures', group.measures.map((measure) => createMeasureCard(measure))));
            }
            if (group.items.length) {
                panel.appendChild(
                    buildPanelSection(
                        'OMR Items',
                        group.items
                            .slice()
                            .sort(compareAnalysisItems)
                            .map((item) => createItemCard(item)),
                    ),
                );
            }
            analysisView.appendChild(panel);
        });
}

function compareAnalysisItems(left, right) {
    const leftType = itemSortRank(left.type);
    const rightType = itemSortRank(right.type);
    return leftType - rightType
        || ((left.track || 0) - (right.track || 0))
        || (left.bbox[1] - right.bbox[1])
        || (left.bbox[0] - right.bbox[0]);
}

function itemSortRank(type) {
    return {
        chord: 0,
        time_signature: 1,
        clef: 0,
        key_signature: 2,
        accidental: 3,
        note: 4,
        rest: 5,
        barline: 6,
    }[type] ?? 99;
}

function buildPanelSection(titleText, cards) {
    const section = document.createElement('div');
    section.className = 'analysis-section';

    const title = document.createElement('div');
    title.className = 'analysis-section-title';
    title.innerText = titleText;
    section.appendChild(title);

    const grid = document.createElement('div');
    grid.className = 'analysis-chip-grid';
    cards.forEach((card) => grid.appendChild(card));
    section.appendChild(grid);

    return section;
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
    value.innerText = `BBox ${formatBbox(measure.bbox)}`;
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
    if (measure.chords.length) {
        metaParts.push(`코드 ${measure.chords.join(' · ')}`);
    }
    meta.innerText = metaParts.join(' · ') || '위치 기반 마디';
    chip.appendChild(meta);

    return chip;
}

function createSystemCard(system) {
    const chip = document.createElement('article');
    chip.className = 'analysis-chip analysis-chip--system';

    const type = document.createElement('div');
    type.className = 'analysis-chip-type';
    type.innerText = `System ${system.system}`;
    chip.appendChild(type);

    const value = document.createElement('strong');
    value.className = 'analysis-chip-label';
    value.innerText = `Track ${system.track_count}`;
    chip.appendChild(value);

    const meta = document.createElement('div');
    meta.className = 'analysis-chip-meta';
    meta.innerText = `페이지 ${system.page} · BBox ${formatBbox(system.bbox)}`;
    chip.appendChild(meta);

    return chip;
}

function createItemCard(item) {
    const chip = document.createElement('article');
    chip.className = `analysis-chip analysis-chip--${item.type || 'generic'}`;

    const type = document.createElement('div');
    type.className = 'analysis-chip-type';
    type.innerText = TYPE_LABELS[item.type] || item.type || 'Unknown';
    chip.appendChild(type);

    const value = document.createElement('strong');
    value.className = 'analysis-chip-label';
    value.innerText = getPrimaryValue(item) || '-';
    chip.appendChild(value);

    const meta = document.createElement('div');
    meta.className = 'analysis-chip-meta';
    const metaParts = [];
    if (item.page) {
        metaParts.push(`페이지 ${item.page}`);
    }
    if (item.system) {
        metaParts.push(`시스템 ${item.system}`);
    }
    if (item.track !== null && item.track !== undefined) {
        metaParts.push(`트랙 ${item.track}`);
    }
    if (item.label && item.type === 'note' && item.details && item.details.pitch) {
        metaParts.push(`값 ${item.label}`);
    }
    metaParts.push(`BBox ${formatBbox(item.bbox)}`);
    formatDetailEntries(item.details || {}).forEach((entry) => metaParts.push(entry));
    meta.innerText = metaParts.join(' · ');
    chip.appendChild(meta);

    return chip;
}

function initializeLayerControls() {
    layerControls.innerHTML = '';

    FILTER_DEFINITIONS.forEach((definition) => {
        const label = document.createElement('label');
        label.className = 'layer-chip';

        const input = document.createElement('input');
        input.type = 'checkbox';
        input.checked = true;
        input.dataset.layerType = definition.key;
        input.addEventListener('change', (event) => {
            const layerType = event.target.dataset.layerType;
            if (event.target.checked) {
                activeLayerTypes.add(layerType);
            } else {
                activeLayerTypes.delete(layerType);
            }
            renderFilteredAnalysis();
        });
        label.appendChild(input);

        const text = document.createElement('span');
        text.innerText = definition.label;
        label.appendChild(text);

        layerControls.appendChild(label);
    });
}
