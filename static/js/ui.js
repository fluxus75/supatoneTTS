import { state } from './state.js';

export const elements = {
    healthDot: null,
    healthText: null,
    textInput: null,
    charCount: null,
    fileInput: null,
    uploadBtn: null,
    fileName: null,
    modelSelect: null,
    modelHint: null,
    voiceSelect: null,
    languageSelect: null,
    formatSelect: null,
    bitrateGroup: null,
    bitrateSelect: null,
    speedSlider: null,
    speedValue: null,
    qualitySelect: null,
    splitCheckbox: null,
    qwen3Options: null,
    referenceAudioInput: null,
    referenceAudioName: null,
    referenceTextInput: null,
    voiceDescriptionInput: null,
    generateBtn: null,
    progressSection: null,
    progressFill: null,
    progressText: null,
    progressPercent: null,
    resultsSection: null,
    resultsList: null,
    downloadZipBtn: null,
};

export function initElements() {
    elements.healthDot = document.getElementById('healthDot');
    elements.healthText = document.getElementById('healthText');
    elements.textInput = document.getElementById('textInput');
    elements.charCount = document.getElementById('charCount');
    elements.fileInput = document.getElementById('fileInput');
    elements.uploadBtn = document.getElementById('uploadBtn');
    elements.fileName = document.getElementById('fileName');
    elements.modelSelect = document.getElementById('modelSelect');
    elements.modelHint = document.getElementById('modelHint');
    elements.voiceSelect = document.getElementById('voiceSelect');
    elements.languageSelect = document.getElementById('languageSelect');
    elements.formatSelect = document.getElementById('formatSelect');
    elements.bitrateGroup = document.getElementById('bitrateGroup');
    elements.bitrateSelect = document.getElementById('bitrateSelect');
    elements.speedSlider = document.getElementById('speedSlider');
    elements.speedValue = document.getElementById('speedValue');
    elements.qualitySelect = document.getElementById('qualitySelect');
    elements.splitCheckbox = document.getElementById('splitCheckbox');
    elements.qwen3Options = document.getElementById('qwen3Options');
    elements.referenceAudioInput = document.getElementById('referenceAudioInput');
    elements.referenceAudioName = document.getElementById('referenceAudioName');
    elements.referenceTextInput = document.getElementById('referenceTextInput');
    elements.voiceDescriptionInput = document.getElementById('voiceDescriptionInput');
    elements.generateBtn = document.getElementById('generateBtn');
    elements.progressSection = document.getElementById('progressSection');
    elements.progressFill = document.getElementById('progressFill');
    elements.progressText = document.getElementById('progressText');
    elements.progressPercent = document.getElementById('progressPercent');
    elements.resultsSection = document.getElementById('resultsSection');
    elements.resultsList = document.getElementById('resultsList');
    elements.downloadZipBtn = document.getElementById('downloadZipBtn');
}

export function updateHealthUI(isHealthy) {
    elements.healthDot.className = `status-dot ${isHealthy ? 'healthy' : 'unhealthy'}`;
    elements.healthText.textContent = isHealthy ? '정상' : '오류';
    state.isHealthy = isHealthy;
    updateGenerateButton();
}

export function populateSelect(selectEl, items, defaultValue, displayFn) {
    selectEl.innerHTML = '';
    items.forEach((item) => {
        const option = document.createElement('option');
        option.value = item;
        option.textContent = displayFn ? displayFn(item) : item;
        if (item === defaultValue) {
            option.selected = true;
        }
        selectEl.appendChild(option);
    });
}

export function updateGenerateButton() {
    const hasInput = state.text.trim().length > 0 || state.selectedFile !== null;
    elements.generateBtn.disabled = !hasInput || !state.isHealthy || state.isGenerating;
}

export function setGenerating(isGenerating) {
    state.isGenerating = isGenerating;
    elements.generateBtn.classList.toggle('btn--loading', isGenerating);
    elements.generateBtn.disabled = isGenerating;

    elements.textInput.disabled = isGenerating;
    elements.uploadBtn.disabled = isGenerating;
    elements.modelSelect.disabled = isGenerating;
    elements.voiceSelect.disabled = isGenerating;
    elements.languageSelect.disabled = isGenerating;
    elements.formatSelect.disabled = isGenerating;
    elements.bitrateSelect.disabled = isGenerating;
    elements.speedSlider.disabled = isGenerating;
    elements.qualitySelect.disabled = isGenerating;
    elements.splitCheckbox.disabled = isGenerating;
    elements.referenceAudioInput.disabled = isGenerating;
    elements.referenceTextInput.disabled = isGenerating;
    elements.voiceDescriptionInput.disabled = isGenerating;
}

export function showProgress(show = true) {
    elements.progressSection.hidden = !show;
    if (show) {
        updateProgress(0, '처리 중...');
    }
}

export function updateProgress(percent, text = null) {
    elements.progressFill.style.width = `${percent}%`;
    elements.progressPercent.textContent = `${percent}%`;
    if (text) {
        elements.progressText.textContent = text;
    }
}

export function showResults(results) {
    state.results = results;
    elements.resultsSection.hidden = false;
    elements.resultsList.innerHTML = '';

    results.forEach((result, index) => {
        const li = document.createElement('li');
        li.className = 'result-item';

        const duration = result.duration ? `${result.duration.toFixed(1)}초` : '';

        li.innerHTML = `
            <span class="result-item__number">${index + 1}</span>
            <div class="result-item__info">
                <div class="result-item__text">${escapeHtml(result.text || `파일 ${index + 1}`)}</div>
                <div class="result-item__meta">${duration}</div>
            </div>
            <div class="result-item__actions">
                <button class="result-item__btn play-btn" data-index="${index}" title="재생">
                    ▶
                </button>
                <button class="result-item__btn download-btn" data-index="${index}" title="다운로드">
                    ↓
                </button>
            </div>
        `;

        elements.resultsList.appendChild(li);
    });

    elements.downloadZipBtn.hidden = results.length <= 1;
}

export function updatePlayButton(index, isPlaying) {
    const btn = elements.resultsList.querySelector(`.play-btn[data-index="${index}"]`);
    if (btn) {
        btn.textContent = isPlaying ? '⏸' : '▶';
        btn.classList.toggle('playing', isPlaying);
    }
}

export function clearResults(audioPlayer) {
    state.results.forEach((result) => {
        if (result.audioUrl && result.audioUrl.startsWith('blob:')) {
            URL.revokeObjectURL(result.audioUrl);
        }
    });
    state.results = [];
    elements.resultsSection.hidden = true;
    elements.resultsList.innerHTML = '';
    audioPlayer.stop();
}

export function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
