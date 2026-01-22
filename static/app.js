/**
 * Supertonic TTS Web UI
 * Pure vanilla JS implementation
 */

// ============================================================================
// State Management
// ============================================================================

const state = {
    voices: [],
    languages: [],
    formats: [],
    text: '',
    selectedFile: null,
    options: {
        voice: 'F1',
        language: 'ko',
        format: 'wav',
        bitrate: 192,
        speed: 1.0,
        total_steps: 5,
        split_sentences: true,
    },
    currentTaskId: null,
    results: [],
    isGenerating: false,
    isHealthy: false,
    currentAudio: null,
    currentPlayingIndex: null,
};

// Language display names
const LANGUAGE_NAMES = {
    ko: '한국어',
    en: '영어',
    es: '스페인어',
    pt: '포르투갈어',
    fr: '프랑스어',
};

// ============================================================================
// API Client
// ============================================================================

const api = {
    baseUrl: '/api',

    async fetch(endpoint, options = {}) {
        const url = `${this.baseUrl}${endpoint}`;
        const config = {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers,
            },
            ...options,
        };

        try {
            const response = await fetch(url, config);

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));
                throw new Error(errorData.error || `HTTP ${response.status}`);
            }

            return response;
        } catch (error) {
            if (error.name === 'TypeError' && error.message === 'Failed to fetch') {
                throw new Error('서버 연결 실패');
            }
            throw error;
        }
    },

    async getHealth() {
        const res = await this.fetch('/health');
        return res.json();
    },

    async getVoices() {
        const res = await this.fetch('/voices');
        return res.json();
    },

    async getLanguages() {
        const res = await this.fetch('/languages');
        return res.json();
    },

    async getFormats() {
        const res = await this.fetch('/formats');
        return res.json();
    },

    async synthesize(data) {
        const res = await this.fetch('/synthesize', {
            method: 'POST',
            body: JSON.stringify(data),
        });
        return res.json();
    },

    async synthesizeFile(file, options) {
        const formData = new FormData();
        formData.append('file', file);

        Object.entries(options).forEach(([key, value]) => {
            formData.append(key, value);
        });

        const res = await fetch(`${this.baseUrl}/synthesize/file`, {
            method: 'POST',
            body: formData,
        });

        if (!res.ok) {
            const errorData = await res.json().catch(() => ({}));
            throw new Error(errorData.error || `HTTP ${res.status}`);
        }

        return res.json();
    },

    async getStatus(taskId) {
        const res = await this.fetch(`/status/${taskId}`);
        return res.json();
    },

    getDownloadUrl(taskId) {
        return `${this.baseUrl}/download/${taskId}`;
    },

    getZipDownloadUrl(taskId) {
        return `${this.baseUrl}/download/${taskId}/zip`;
    },
};

// ============================================================================
// Polling Manager
// ============================================================================

class PollingManager {
    constructor() {
        this.intervalId = null;
        this.interval = 1000;
    }

    start(taskId, onProgress, onComplete, onError) {
        this.stop();

        this.intervalId = setInterval(async () => {
            try {
                const status = await api.getStatus(taskId);

                if (status.status === 'processing') {
                    onProgress(status.progress);
                } else if (status.status === 'completed') {
                    this.stop();
                    onComplete(status);
                } else if (status.status === 'failed') {
                    this.stop();
                    onError(new Error(status.error || '음성 생성 실패'));
                }
            } catch (error) {
                this.stop();
                onError(error);
            }
        }, this.interval);
    }

    stop() {
        if (this.intervalId) {
            clearInterval(this.intervalId);
            this.intervalId = null;
        }
    }
}

const pollingManager = new PollingManager();

// ============================================================================
// Audio Player
// ============================================================================

class AudioPlayer {
    constructor() {
        this.audio = null;
        this.currentIndex = null;
    }

    play(src, index, onEnded) {
        // Stop current audio if playing different track
        if (this.audio && this.currentIndex !== index) {
            this.stop();
        }

        if (!this.audio || this.currentIndex !== index) {
            this.audio = new Audio(src);
            this.currentIndex = index;

            this.audio.addEventListener('ended', () => {
                this.currentIndex = null;
                onEnded?.();
            });
        }

        this.audio.play().catch((err) => {
            // Handle autoplay restrictions or other playback errors
            this.currentIndex = null;
        });
    }

    pause() {
        if (this.audio) {
            this.audio.pause();
        }
    }

    stop() {
        if (this.audio) {
            this.audio.pause();
            this.audio.currentTime = 0;
            this.audio = null;
            this.currentIndex = null;
        }
    }

    isPlaying(index) {
        return this.audio && this.currentIndex === index && !this.audio.paused;
    }

    togglePlayPause(src, index, onEnded) {
        if (this.isPlaying(index)) {
            this.pause();
            return false;
        } else {
            this.play(src, index, onEnded);
            return true;
        }
    }
}

const audioPlayer = new AudioPlayer();

// ============================================================================
// Toast Notifications
// ============================================================================

const toast = {
    container: null,

    init() {
        this.container = document.getElementById('toastContainer');
    },

    show(message, type = 'info', duration = 4000) {
        const toastEl = document.createElement('div');
        toastEl.className = `toast toast--${type}`;

        const icons = {
            success: '✓',
            error: '✕',
            warning: '!',
            info: 'ℹ',
        };

        const iconEl = document.createElement('span');
        iconEl.className = 'toast__icon';
        iconEl.textContent = icons[type] || icons.info;

        const msgEl = document.createElement('span');
        msgEl.className = 'toast__message';
        msgEl.textContent = message;

        toastEl.appendChild(iconEl);
        toastEl.appendChild(msgEl);

        this.container.appendChild(toastEl);

        setTimeout(() => {
            toastEl.classList.add('toast--leaving');
            setTimeout(() => {
                toastEl.remove();
            }, 300);
        }, duration);
    },

    success(message) {
        this.show(message, 'success');
    },

    error(message) {
        this.show(message, 'error', 5000);
    },

    warning(message) {
        this.show(message, 'warning');
    },
};

// ============================================================================
// DOM Elements
// ============================================================================

const elements = {
    // Health
    healthDot: null,
    healthText: null,

    // Input
    textInput: null,
    charCount: null,
    fileInput: null,
    uploadBtn: null,
    fileName: null,

    // Options
    voiceSelect: null,
    languageSelect: null,
    formatSelect: null,
    bitrateGroup: null,
    bitrateSelect: null,
    speedSlider: null,
    speedValue: null,
    qualitySelect: null,
    splitCheckbox: null,

    // Generate
    generateBtn: null,

    // Progress
    progressSection: null,
    progressFill: null,
    progressText: null,
    progressPercent: null,

    // Results
    resultsSection: null,
    resultsList: null,
    downloadZipBtn: null,
};

function initElements() {
    elements.healthDot = document.getElementById('healthDot');
    elements.healthText = document.getElementById('healthText');
    elements.textInput = document.getElementById('textInput');
    elements.charCount = document.getElementById('charCount');
    elements.fileInput = document.getElementById('fileInput');
    elements.uploadBtn = document.getElementById('uploadBtn');
    elements.fileName = document.getElementById('fileName');
    elements.voiceSelect = document.getElementById('voiceSelect');
    elements.languageSelect = document.getElementById('languageSelect');
    elements.formatSelect = document.getElementById('formatSelect');
    elements.bitrateGroup = document.getElementById('bitrateGroup');
    elements.bitrateSelect = document.getElementById('bitrateSelect');
    elements.speedSlider = document.getElementById('speedSlider');
    elements.speedValue = document.getElementById('speedValue');
    elements.qualitySelect = document.getElementById('qualitySelect');
    elements.splitCheckbox = document.getElementById('splitCheckbox');
    elements.generateBtn = document.getElementById('generateBtn');
    elements.progressSection = document.getElementById('progressSection');
    elements.progressFill = document.getElementById('progressFill');
    elements.progressText = document.getElementById('progressText');
    elements.progressPercent = document.getElementById('progressPercent');
    elements.resultsSection = document.getElementById('resultsSection');
    elements.resultsList = document.getElementById('resultsList');
    elements.downloadZipBtn = document.getElementById('downloadZipBtn');
}

// ============================================================================
// UI Update Functions
// ============================================================================

function updateHealthUI(isHealthy) {
    elements.healthDot.className = `status-dot ${isHealthy ? 'healthy' : 'unhealthy'}`;
    elements.healthText.textContent = isHealthy ? '정상' : '오류';
    state.isHealthy = isHealthy;
    updateGenerateButton();
}

function populateSelect(selectEl, items, defaultValue, displayFn) {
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

function updateGenerateButton() {
    const hasInput = state.text.trim().length > 0 || state.selectedFile !== null;
    elements.generateBtn.disabled = !hasInput || !state.isHealthy || state.isGenerating;
}

function setGenerating(isGenerating) {
    state.isGenerating = isGenerating;
    elements.generateBtn.classList.toggle('btn--loading', isGenerating);
    elements.generateBtn.disabled = isGenerating;

    // Disable inputs during generation
    elements.textInput.disabled = isGenerating;
    elements.uploadBtn.disabled = isGenerating;
    elements.voiceSelect.disabled = isGenerating;
    elements.languageSelect.disabled = isGenerating;
    elements.formatSelect.disabled = isGenerating;
    elements.bitrateSelect.disabled = isGenerating;
    elements.speedSlider.disabled = isGenerating;
    elements.qualitySelect.disabled = isGenerating;
    elements.splitCheckbox.disabled = isGenerating;
}

function showProgress(show = true) {
    elements.progressSection.hidden = !show;
    if (show) {
        updateProgress(0, '처리 중...');
    }
}

function updateProgress(percent, text = null) {
    elements.progressFill.style.width = `${percent}%`;
    elements.progressPercent.textContent = `${percent}%`;
    if (text) {
        elements.progressText.textContent = text;
    }
}

function showResults(results) {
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

    // Show ZIP download button if multiple results
    elements.downloadZipBtn.hidden = results.length <= 1;
}

function updatePlayButton(index, isPlaying) {
    const btn = elements.resultsList.querySelector(`.play-btn[data-index="${index}"]`);
    if (btn) {
        btn.textContent = isPlaying ? '⏸' : '▶';
        btn.classList.toggle('playing', isPlaying);
    }
}

function clearResults() {
    // Revoke existing object URLs to prevent memory leak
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

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ============================================================================
// Event Handlers
// ============================================================================

function setupEventListeners() {
    // Text input
    elements.textInput.addEventListener('input', (e) => {
        state.text = e.target.value;
        elements.charCount.textContent = state.text.length;
        updateGenerateButton();
    });

    // File upload
    elements.uploadBtn.addEventListener('click', () => {
        elements.fileInput.click();
    });

    elements.fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            state.selectedFile = file;
            elements.fileName.textContent = file.name;
            updateGenerateButton();
        }
    });

    // Options
    elements.voiceSelect.addEventListener('change', (e) => {
        state.options.voice = e.target.value;
    });

    elements.languageSelect.addEventListener('change', (e) => {
        state.options.language = e.target.value;
    });

    elements.formatSelect.addEventListener('change', (e) => {
        state.options.format = e.target.value;
        // Show/hide bitrate based on format
        elements.bitrateGroup.hidden = e.target.value === 'wav';
    });

    elements.bitrateSelect.addEventListener('change', (e) => {
        state.options.bitrate = parseInt(e.target.value, 10);
    });

    elements.speedSlider.addEventListener('input', (e) => {
        state.options.speed = parseFloat(e.target.value);
        elements.speedValue.textContent = state.options.speed.toFixed(1);
    });

    elements.qualitySelect.addEventListener('change', (e) => {
        state.options.total_steps = parseInt(e.target.value, 10);
    });

    elements.splitCheckbox.addEventListener('change', (e) => {
        state.options.split_sentences = e.target.checked;
    });

    // Generate button
    elements.generateBtn.addEventListener('click', handleGenerate);

    // Results list event delegation
    elements.resultsList.addEventListener('click', (e) => {
        const playBtn = e.target.closest('.play-btn');
        const downloadBtn = e.target.closest('.download-btn');

        if (playBtn) {
            const index = parseInt(playBtn.dataset.index, 10);
            handlePlay(index);
        } else if (downloadBtn) {
            const index = parseInt(downloadBtn.dataset.index, 10);
            handleDownload(index);
        }
    });

    // ZIP download
    elements.downloadZipBtn.addEventListener('click', handleZipDownload);

    // Keyboard shortcut (Ctrl+Enter to generate)
    document.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            if (!elements.generateBtn.disabled) {
                handleGenerate();
            }
        }
    });
}

// ============================================================================
// Synthesis Handlers
// ============================================================================

async function handleGenerate() {
    // Validate input
    if (!state.text.trim() && !state.selectedFile) {
        toast.error('텍스트를 입력하거나 파일을 업로드해주세요');
        return;
    }

    if (state.text.length > 5000) {
        toast.error('텍스트가 너무 깁니다 (최대 5000자)');
        return;
    }

    setGenerating(true);
    clearResults();

    try {
        let response;

        if (state.selectedFile) {
            // File upload - always async
            showProgress(true);
            updateProgress(0, '파일 업로드 중...');

            response = await api.synthesizeFile(state.selectedFile, state.options);
            await handleAsyncResponse(response);
        } else {
            // Text synthesis
            const requestData = {
                text: state.text,
                ...state.options,
            };

            response = await api.synthesize(requestData);

            if (response.mode === 'sync') {
                await handleSyncResponse(response);
            } else {
                showProgress(true);
                await handleAsyncResponse(response);
            }
        }
    } catch (error) {
        console.error('Synthesis error:', error);
        toast.error(error.message || '음성 생성 실패');
        showProgress(false);
    } finally {
        setGenerating(false);
    }
}

async function handleSyncResponse(response) {
    // Decode base64 audio
    const audioData = base64ToBlob(response.audio_base64, getMimeType(response.format));
    const audioUrl = URL.createObjectURL(audioData);

    const results = [
        {
            text: state.text,
            duration: response.duration_seconds,
            audioUrl,
            audioBlob: audioData,
            format: response.format,
        },
    ];

    showResults(results);
    toast.success('음성 생성 완료');
}

async function handleAsyncResponse(response) {
    state.currentTaskId = response.task_id;
    updateProgress(0, '처리 대기 중...');

    return new Promise((resolve, reject) => {
        pollingManager.start(
            response.task_id,
            // onProgress
            (progress) => {
                updateProgress(progress, '음성 생성 중...');
            },
            // onComplete
            async (status) => {
                try {
                    showProgress(false);

                    // Fetch the result file(s)
                    const downloadUrl = api.getDownloadUrl(status.task_id);

                    // For async results, we create a single result entry
                    // The actual file might be a ZIP with multiple files
                    const results = [
                        {
                            text: state.text || state.selectedFile?.name || '생성된 파일',
                            downloadUrl,
                            taskId: status.task_id,
                            format: state.options.format,
                        },
                    ];

                    // Try to fetch and create blob URL for preview
                    try {
                        const audioResponse = await fetch(downloadUrl);
                        const audioBlob = await audioResponse.blob();

                        // Check if it's a ZIP file
                        if (audioBlob.type === 'application/zip' || status.file_path?.endsWith('.zip')) {
                            results[0].isZip = true;
                            results[0].text = '다중 파일 (ZIP)';
                        } else {
                            results[0].audioUrl = URL.createObjectURL(audioBlob);
                            results[0].audioBlob = audioBlob;
                        }
                    } catch (err) {
                        console.warn('Could not create preview:', err);
                    }

                    showResults(results);
                    toast.success('음성 생성 완료');
                    resolve();
                } catch (error) {
                    reject(error);
                }
            },
            // onError
            (error) => {
                showProgress(false);
                toast.error(error.message || '음성 생성 실패');
                reject(error);
            }
        );
    });
}

// ============================================================================
// Playback & Download Handlers
// ============================================================================

function handlePlay(index) {
    const result = state.results[index];
    if (!result || !result.audioUrl) {
        if (result?.isZip) {
            toast.warning('ZIP 파일은 미리듣기를 지원하지 않습니다');
        }
        return;
    }

    // Reset all other play buttons
    state.results.forEach((_, i) => {
        if (i !== index) {
            updatePlayButton(i, false);
        }
    });

    const isNowPlaying = audioPlayer.togglePlayPause(result.audioUrl, index, () => {
        updatePlayButton(index, false);
    });

    updatePlayButton(index, isNowPlaying);
}

function handleDownload(index) {
    const result = state.results[index];
    if (!result) return;

    if (result.downloadUrl) {
        // Async result - direct download
        downloadFile(result.downloadUrl, `supertonic_${index + 1}.${result.format}`);
    } else if (result.audioBlob) {
        // Sync result - download from blob
        const url = URL.createObjectURL(result.audioBlob);
        downloadFile(url, `supertonic_${index + 1}.${result.format}`);
        URL.revokeObjectURL(url);
    }
}

function handleZipDownload() {
    if (state.currentTaskId) {
        const zipUrl = api.getZipDownloadUrl(state.currentTaskId);
        downloadFile(zipUrl, `supertonic_${state.currentTaskId}.zip`);
    } else if (state.results.length === 1 && state.results[0].audioBlob) {
        // Single sync result - create ZIP client-side (fallback)
        handleDownload(0);
    }
}

function downloadFile(url, filename) {
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}

// ============================================================================
// Utility Functions
// ============================================================================

function base64ToBlob(base64, mimeType) {
    const byteChars = atob(base64);
    const byteNumbers = new Array(byteChars.length);

    for (let i = 0; i < byteChars.length; i++) {
        byteNumbers[i] = byteChars.charCodeAt(i);
    }

    const byteArray = new Uint8Array(byteNumbers);
    return new Blob([byteArray], { type: mimeType });
}

function getMimeType(format) {
    const mimeTypes = {
        wav: 'audio/wav',
        mp3: 'audio/mpeg',
        ogg: 'audio/ogg',
    };
    return mimeTypes[format] || 'audio/wav';
}

// ============================================================================
// Initialization
// ============================================================================

async function loadOptions() {
    try {
        const [voicesData, languagesData, formatsData] = await Promise.all([
            api.getVoices(),
            api.getLanguages(),
            api.getFormats(),
        ]);

        state.voices = voicesData.voices;
        state.languages = languagesData.languages;
        state.formats = formatsData.formats;

        // Populate selects
        populateSelect(elements.voiceSelect, state.voices, voicesData.default_voice);
        populateSelect(elements.languageSelect, state.languages, languagesData.default_language, (lang) => LANGUAGE_NAMES[lang] || lang);
        populateSelect(elements.formatSelect, state.formats, formatsData.default_format, (fmt) => fmt.toUpperCase());

        // Set default options
        state.options.voice = voicesData.default_voice;
        state.options.language = languagesData.default_language;
        state.options.format = formatsData.default_format;

        // Hide bitrate if WAV is default
        elements.bitrateGroup.hidden = state.options.format === 'wav';
    } catch (error) {
        console.error('Failed to load options:', error);
        toast.error('옵션 로드 실패');
    }
}

async function checkHealth() {
    try {
        const health = await api.getHealth();
        updateHealthUI(health.status === 'healthy' && health.model_loaded);
    } catch (error) {
        console.error('Health check failed:', error);
        updateHealthUI(false);
    }
}

async function init() {
    // Initialize elements
    initElements();

    // Initialize toast
    toast.init();

    // Setup event listeners
    setupEventListeners();

    // Initial health check
    await checkHealth();

    // Load options if healthy
    if (state.isHealthy) {
        await loadOptions();
    }

    // Periodic health check (every 30 seconds)
    setInterval(checkHealth, 30000);
}

// Start application when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
