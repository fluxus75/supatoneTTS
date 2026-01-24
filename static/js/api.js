export const api = {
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

        const response = await fetch(url, config);

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || `HTTP ${response.status}`);
        }

        return response;
    },

    async getHealth() {
        const res = await this.fetch('/health');
        return res.json();
    },

    async getVoicesByModel(model) {
        const res = await this.fetch(`/voices?model=${encodeURIComponent(model)}`);
        return res.json();
    },

    async getLanguagesByModel(model) {
        const res = await this.fetch(`/languages?model=${encodeURIComponent(model)}`);
        return res.json();
    },

    async getFormats() {
        const res = await this.fetch('/formats');
        return res.json();
    },

    async getModels() {
        const res = await this.fetch('/models');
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
