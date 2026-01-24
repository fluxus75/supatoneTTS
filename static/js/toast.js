export const toast = {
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
