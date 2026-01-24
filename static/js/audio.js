export class AudioPlayer {
    constructor() {
        this.audio = null;
        this.currentIndex = null;
    }

    play(src, index, onEnded) {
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

        this.audio.play().catch(() => {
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
        }
        this.play(src, index, onEnded);
        return true;
    }
}
