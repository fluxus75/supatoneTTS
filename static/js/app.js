import { api } from './api.js';
import { AudioPlayer } from './audio.js';
import { PollingManager } from './polling.js';
import { toast } from './toast.js';
import { LANGUAGE_NAMES, state } from './state.js';
import {
    clearResults,
    elements,
    initElements,
    populateSelect,
    setGenerating,
    showProgress,
    showResults,
    updateGenerateButton,
    updateHealthUI,
    updatePlayButton,
    updateProgress,
} from './ui.js';
import { base64ToBlob, downloadFile, getMimeType } from './utils.js';

const pollingManager = new PollingManager();
const audioPlayer = new AudioPlayer();

function setupEventListeners() {
    elements.textInput.addEventListener('input', (e) => {
        state.text = e.target.value;
        elements.charCount.textContent = state.text.length;
        updateGenerateButton();
    });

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

    elements.modelSelect.addEventListener('change', async (e) => {
        state.options.model = e.target.value;
        updateModelHint();
        toggleQwen3Options();
        await updateModelOptions();
    });

    elements.voiceSelect.addEventListener('change', (e) => {
        state.options.voice = e.target.value;
    });

    elements.languageSelect.addEventListener('change', (e) => {
        state.options.language = e.target.value;
    });

    elements.formatSelect.addEventListener('change', (e) => {
        state.options.format = e.target.value;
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

    elements.referenceAudioInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        state.qwen3.referenceAudioFile = file || null;
        state.qwen3.referenceAudioBase64 = null;
        elements.referenceAudioName.textContent = file ? file.name : '선택된 파일 없음';

        if (!file) {
            return;
        }

        const reader = new FileReader();
        reader.onload = () => {
            const result = reader.result || '';
            const parts = String(result).split(',');
            state.qwen3.referenceAudioBase64 = parts.length > 1 ? parts[1] : '';
        };
        reader.readAsDataURL(file);
    });

    elements.referenceTextInput.addEventListener('input', (e) => {
        state.qwen3.referenceText = e.target.value;
    });

    elements.voiceDescriptionInput.addEventListener('input', (e) => {
        state.qwen3.voiceDescription = e.target.value;
    });

    elements.generateBtn.addEventListener('click', handleGenerate);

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

    elements.downloadZipBtn.addEventListener('click', handleZipDownload);

    document.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            if (!elements.generateBtn.disabled) {
                handleGenerate();
            }
        }
    });
}

async function handleGenerate() {
    if (!state.text.trim() && !state.selectedFile) {
        toast.error('텍스트를 입력하거나 파일을 업로드해주세요');
        return;
    }

    if (state.text.length > 5000) {
        toast.error('텍스트가 너무 깁니다 (최대 5000자)');
        return;
    }

    setGenerating(true);
    clearResults(audioPlayer);

    try {
        let response;

        if (state.selectedFile) {
            showProgress(true);
            updateProgress(0, '파일 업로드 중...');

            response = await api.synthesizeFile(state.selectedFile, state.options);
            await handleAsyncResponse(response);
        } else {
            const requestData = {
                text: state.text,
                ...state.options,
            };
            if (state.options.model === 'qwen3') {
                requestData.reference_audio = state.qwen3.referenceAudioBase64;
                requestData.reference_text = state.qwen3.referenceText || null;
                requestData.voice_description = state.qwen3.voiceDescription || null;
            }

            response = await api.synthesize(requestData);

            if (response.mode === 'sync') {
                await handleSyncResponse(response);
            } else {
                showProgress(true);
                await handleAsyncResponse(response);
            }
        }
    } catch (error) {
        toast.error(error.message || '음성 생성 실패');
        showProgress(false);
    } finally {
        setGenerating(false);
    }
}

async function handleSyncResponse(response) {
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
            (progress) => {
                updateProgress(progress, '음성 생성 중...');
            },
            async (status) => {
                try {
                    showProgress(false);

                    const downloadUrl = api.getDownloadUrl(status.task_id);

                    const results = [
                        {
                            text: state.text || state.selectedFile?.name || '생성된 파일',
                            downloadUrl,
                            taskId: status.task_id,
                            format: state.options.format,
                        },
                    ];

                    try {
                        const audioResponse = await fetch(downloadUrl);
                        const audioBlob = await audioResponse.blob();

                        if (audioBlob.type === 'application/zip' || status.file_path?.endsWith('.zip')) {
                            results[0].isZip = true;
                            results[0].text = '다중 파일 (ZIP)';
                        } else {
                            results[0].audioUrl = URL.createObjectURL(audioBlob);
                            results[0].audioBlob = audioBlob;
                        }
                    } catch (error) {
                        toast.warning('미리듣기를 준비하지 못했습니다');
                    }

                    showResults(results);
                    toast.success('음성 생성 완료');
                    resolve();
                } catch (error) {
                    reject(error);
                }
            },
            (error) => {
                showProgress(false);
                toast.error(error.message || '음성 생성 실패');
                reject(error);
            },
            api
        );
    });
}

function handlePlay(index) {
    const result = state.results[index];
    if (!result || !result.audioUrl) {
        if (result?.isZip) {
            toast.warning('ZIP 파일은 미리듣기를 지원하지 않습니다');
        }
        return;
    }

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
        downloadFile(result.downloadUrl, `supertonic_${index + 1}.${result.format}`);
    } else if (result.audioBlob) {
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
        handleDownload(0);
    }
}

async function loadOptions() {
    try {
        const [modelsData, formatsData] = await Promise.all([
            api.getModels(),
            api.getFormats(),
        ]);

        state.models = modelsData.models || [];
        state.formats = formatsData.formats;

        const defaultModel = modelsData.default_model || 'supertonic';
        state.options.model = defaultModel;

        populateSelect(
            elements.modelSelect,
            state.models.map((model) => model.model),
            defaultModel,
            (model) => getModelLabel(model)
        );
        updateModelHint();
        toggleQwen3Options();

        populateSelect(elements.formatSelect, state.formats, formatsData.default_format, (fmt) => fmt.toUpperCase());
        state.options.format = formatsData.default_format;
        elements.bitrateGroup.hidden = state.options.format === 'wav';

        await updateModelOptions();
    } catch (error) {
        toast.error('옵션 로드 실패');
    }
}

function getModelLabel(model) {
    const info = state.models.find((item) => item.model === model);
    let label = model;

    if (model === 'supertonic') {
        label = 'Supertonic (CPU, 경량)';
    } else if (model === 'qwen3') {
        label = 'Qwen3-TTS (GPU, 고품질)';
    }

    if (info && info.requires_gpu && !info.loaded) {
        label += ' (로드 필요)';
    }

    return label;
}

function updateModelHint() {
    if (state.options.model === 'supertonic') {
        elements.modelHint.textContent = 'CPU 기반 빠른 합성';
        return;
    }
    elements.modelHint.textContent = 'GPU 기반 고품질 합성 (음성 클로닝 지원)';
}

function toggleQwen3Options() {
    elements.qwen3Options.hidden = state.options.model !== 'qwen3';
}

async function updateModelOptions() {
    try {
        const [voicesData, languagesData] = await Promise.all([
            api.getVoicesByModel(state.options.model),
            api.getLanguagesByModel(state.options.model),
        ]);

        state.voices = voicesData.voices || [];
        state.languages = languagesData.languages || [];

        populateSelect(elements.voiceSelect, state.voices, state.options.voice);
        populateSelect(
            elements.languageSelect,
            state.languages,
            state.options.language,
            (lang) => LANGUAGE_NAMES[lang] || lang
        );

        if (state.voices.length) {
            state.options.voice = state.voices.includes(state.options.voice)
                ? state.options.voice
                : state.voices[0];
            elements.voiceSelect.value = state.options.voice;
        }

        if (state.languages.length) {
            state.options.language = state.languages.includes(state.options.language)
                ? state.options.language
                : state.languages[0];
            elements.languageSelect.value = state.options.language;
        }
    } catch (error) {
        toast.error('모델 옵션 로드 실패');
    }
}

async function checkHealth() {
    try {
        const health = await api.getHealth();
        updateHealthUI(health.status === 'healthy' && health.model_loaded);
    } catch (error) {
        updateHealthUI(false);
    }
}

async function init() {
    initElements();
    toast.init();
    setupEventListeners();

    await checkHealth();

    if (state.isHealthy) {
        await loadOptions();
    }

    setInterval(checkHealth, 30000);
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
