# Frontend Codemap

**Last Updated:** 2026-01-24
**Entry Point:** `static/index.html`
**Framework:** Vanilla JavaScript (ES6+)

## File Structure

```
static/
+-- index.html              # Main HTML document
+-- styles.css              # CSS styles (705 lines)
+-- js/                     # Modular JavaScript
    +-- api.js              # API client (100 lines)
    +-- audio.js            # AudioPlayer class (60 lines)
    +-- polling.js          # PollingManager (45 lines)
    +-- state.js            # State management (45 lines)
    +-- toast.js            # Notifications (55 lines)
    +-- ui.js               # UI updates (190 lines)
    +-- utils.js            # Utilities (30 lines)
    +-- app.js              # Main entry (300 lines)
```

## Module Dependencies

```
state.js (no deps)
    ^
    |
api.js --> polling.js
    ^           |
    |           v
    +--------> ui.js <-- toast.js
                ^
                |
audio.js -------+
                |
utils.js -------+
                |
                v
            app.js (main)
```

## State Management (`state.js`)

```javascript
const state = {
    // Available options (from API)
    voices: [],
    languages: [],
    formats: [],
    models: [],

    // User input
    text: '',
    selectedFile: null,

    // Current options
    options: {
        model: 'supertonic',
        voice: 'F1',
        language: 'ko',
        format: 'wav',
        bitrate: 192,
        speed: 1.0,
        total_steps: 5,
        split_sentences: true,
    },

    // Qwen3-specific options
    qwen3: {
        referenceAudioFile: null,
        referenceAudioBase64: null,
        referenceText: '',
        voiceDescription: '',
    },

    // Runtime state
    currentTaskId: null,
    results: [],
    isGenerating: false,
    isHealthy: false,
};
```

## API Client (`api.js`)

### Endpoints

| Method | Path | Function |
|--------|------|----------|
| GET | /api/health | `getHealth()` |
| GET | /api/voices | `getVoices()` |
| GET | /api/voices?model=X | `getVoicesByModel(model)` |
| GET | /api/languages | `getLanguages()` |
| GET | /api/languages?model=X | `getLanguagesByModel(model)` |
| GET | /api/formats | `getFormats()` |
| GET | /api/models | `getModels()` |
| POST | /api/synthesize | `synthesize(data)` |
| POST | /api/synthesize/file | `synthesizeFile(file, opts)` |
| GET | /api/status/{id} | `getStatus(taskId)` |

### Error Handling

```javascript
async fetch(endpoint, options) {
    try {
        const response = await fetch(url, config);
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || `HTTP ${response.status}`);
        }
        return response;
    } catch (error) {
        if (error.message === 'Failed to fetch') {
            throw new Error('서버 연결 실패');
        }
        throw error;
    }
}
```

## Audio Player (`audio.js`)

### AudioPlayer Class

```javascript
class AudioPlayer {
    audio: HTMLAudioElement | null
    currentIndex: number | null

    play(src, index, onEnded)
    pause()
    stop()
    isPlaying(index): boolean
    togglePlayPause(src, index, onEnded): boolean
}
```

## Polling Manager (`polling.js`)

### PollingManager Class

```javascript
class PollingManager {
    intervalId: number | null
    interval: 1000  // 1 second

    start(taskId, onProgress, onComplete, onError)
    stop()
}
```

### Polling Flow

```
start(taskId) --> setInterval --> getStatus(taskId)
                      |                 |
                      |     +-----------+-----------+
                      |     |           |           |
                      |  processing  completed    failed
                      |     |           |           |
                      |  onProgress  onComplete  onError
                      |     |           |           |
                      +-----+       stop()       stop()
```

## Toast Notifications (`toast.js`)

### Toast Types

| Type | Icon | Duration | Color |
|------|------|----------|-------|
| success | ✓ | 4s | Green |
| error | ✕ | 5s | Red |
| warning | ! | 4s | Orange |
| info | ℹ | 4s | Gray |

### Usage

```javascript
toast.success('음성 생성 완료');
toast.error('음성 생성 실패');
toast.warning('ZIP 파일은 미리듣기 불가');
```

## UI Updates (`ui.js`)

### DOM Elements

```javascript
const elements = {
    // Health indicator
    healthDot, healthText,

    // Input section
    textInput, charCount, fileInput, uploadBtn, fileName,

    // Model selection (NEW)
    modelSelect, modelHint,

    // Options
    voiceSelect, languageSelect, formatSelect,
    bitrateGroup, bitrateSelect,
    speedSlider, speedValue, qualitySelect, splitCheckbox,

    // Qwen3 options (NEW)
    qwen3Options, referenceAudioInput, referenceAudioName,
    referenceTextInput, voiceDescriptionInput,

    // Generate
    generateBtn,

    // Progress
    progressSection, progressFill, progressText, progressPercent,

    // Results
    resultsSection, resultsList, downloadZipBtn,
};
```

### Update Functions

| Function | Purpose |
|----------|---------|
| `updateHealthUI(isHealthy)` | Health indicator |
| `populateSelect(el, items, default)` | Populate dropdowns |
| `updateGenerateButton()` | Enable/disable generate |
| `setGenerating(bool)` | Toggle loading state |
| `showProgress(show)` | Show/hide progress |
| `updateProgress(percent, text)` | Update progress bar |
| `showResults(results)` | Display results list |
| `clearResults()` | Clear results |
| `updateModelHint()` | Model description (NEW) |
| `toggleQwen3Options()` | Show/hide Qwen3 opts (NEW) |
| `updateModelOptions()` | Update voices/langs (NEW) |

## Main App (`app.js`)

### Initialization Flow

```
DOMContentLoaded
      |
      v
initElements() --> toast.init() --> setupEventListeners()
      |
      v
checkHealth()
      |
      +-- healthy --> loadOptions()
      |                   |
      |                   v
      |              getModels() + getFormats()
      |                   |
      |                   v
      |              updateModelOptions()
      |
      +-- unhealthy --> show error state
```

### Event Handlers

| Element | Event | Handler |
|---------|-------|---------|
| textInput | input | Update state.text |
| fileInput | change | Set state.selectedFile |
| modelSelect | change | `onModelChange()` (NEW) |
| voiceSelect | change | Update state.options |
| languageSelect | change | Update state.options |
| formatSelect | change | Toggle bitrate visibility |
| speedSlider | input | Update speed display |
| generateBtn | click | `handleGenerate()` |
| resultsList | click | `handlePlay()` / `handleDownload()` |
| downloadZipBtn | click | `handleZipDownload()` |
| document | keydown | Ctrl+Enter → generate |

### Model Change Handler (NEW)

```javascript
async function onModelChange() {
    state.options.model = modelSelect.value;
    updateModelHint();
    toggleQwen3Options();

    // Fetch model-specific options
    const [voices, languages] = await Promise.all([
        api.getVoicesByModel(state.options.model),
        api.getLanguagesByModel(state.options.model),
    ]);

    populateSelect(voiceSelect, voices);
    populateSelect(languageSelect, languages);
}
```

### Synthesis Flow

```
handleGenerate()
      |
      +-- file? --> synthesizeFile() --> handleAsyncResponse()
      |
      +-- text --> synthesize()
                       |
                       +-- sync --> handleSyncResponse()
                       |                  |
                       |                  v
                       |            decode base64
                       |                  |
                       |                  v
                       |            showResults()
                       |
                       +-- async --> handleAsyncResponse()
                                          |
                                          v
                                   pollingManager.start()
                                          |
                                          v
                                   onComplete --> showResults()
```

## CSS Structure (`styles.css`)

### CSS Variables

```css
:root {
    /* Colors */
    --color-primary: #4f46e5;
    --color-success: #10b981;
    --color-error: #ef4444;
    --color-warning: #f59e0b;

    /* Background */
    --bg-primary: #ffffff;
    --bg-secondary: #f9fafb;

    /* Text */
    --text-primary: #111827;
    --text-secondary: #6b7280;

    /* Spacing */
    --spacing-sm: 8px;
    --spacing-md: 16px;
    --spacing-lg: 24px;
}
```

### Component Classes

| Component | Class | Description |
|-----------|-------|-------------|
| Container | `.container` | Max-width 800px |
| Header | `.header` | Title + status |
| Section | `.section` | Card-like container |
| Button | `.btn`, `.btn--primary` | Actions |
| Input | `.textarea`, `.select` | Form inputs |
| Progress | `.progress-bar` | Progress indicator |
| Results | `.result-item` | Result list items |
| Toast | `.toast`, `.toast--success` | Notifications |

### Responsive Breakpoints

| Width | Changes |
|-------|---------|
| 640px | 3-col → 2-col grid |
| 400px | 2-col → 1-col grid |

### Animations

| Name | Duration | Usage |
|------|----------|-------|
| `pulse` | 2s | Health dot |
| `spin` | 0.8s | Loading spinner |
| `fadeIn` | 0.3s | Result items |
| `slideIn` | 0.3s | Toast appear |
| `slideOut` | 0.3s | Toast leave |

## HTML Structure

```html
<body>
  <div class="container">
    <header class="header">
      <!-- Title + health status -->
    </header>

    <main class="main">
      <section class="input-section">
        <!-- Text input + file upload -->
      </section>

      <section class="options-section">
        <!-- Model, voice, language, format... -->
        <div class="qwen3-options" hidden>
          <!-- Reference audio, text, description -->
        </div>
      </section>

      <section class="generate-section">
        <!-- Generate button -->
      </section>

      <section class="progress-section" hidden>
        <!-- Progress bar -->
      </section>

      <section class="results-section" hidden>
        <!-- Results list + ZIP download -->
      </section>
    </main>

    <div class="toast-container">
      <!-- Toast notifications -->
    </div>
  </div>

  <script type="module" src="js/app.js"></script>
</body>
```

## Related Codemaps

- [Architecture](architecture.md) - System overview
- [Backend](backend.md) - API endpoints
- [Data Models](data.md) - Request/response schemas
