export class PollingManager {
    constructor() {
        this.intervalId = null;
        this.interval = 1000;
    }

    start(taskId, onProgress, onComplete, onError, api) {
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
