export const PCM_WORKLET_PROCESSOR_NAME = "neurotalk-pcm16-processor";

export interface PcmWorkletMessage {
  pcm: ArrayBuffer | null;
  level: number;
  flushed?: boolean;
}

/**
 * AudioWorkletProcessor that captures mono Float32 microphone audio at the
 * browser AudioContext's native sample rate, resamples to 16 kHz via linear
 * interpolation, packs little-endian signed 16-bit PCM chunks (100 ms each),
 * and reports normalized RMS microphone activity level for UI feedback.
 */
export const pcmWorkletSource = `
class NeuroTalkPcm16Processor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetRate = opts.targetRate || 16000;
    this.chunkMs = opts.chunkMs || 100;
    this.ratio = sampleRate / this.targetRate;
    this.chunkSize = Math.round((this.targetRate * this.chunkMs) / 1000);
    this.minFlushSamples = Math.max(1, Math.round((this.targetRate * 50) / 1000));
    this.buffer = new Int16Array(this.chunkSize);
    this.bufferIdx = 0;
    this.lastSample = 0;
    this.fractional = 0;
    this.energySum = 0;
    this.capturing = true;

    this.port.onmessage = (event) => {
      const cmd = event && event.data && event.data.type;
      if (cmd === "flush_and_pause") {
        this.flushAndPause();
      } else if (cmd === "pause") {
        this.capturing = false;
        this.bufferIdx = 0;
        this.energySum = 0;
        this.fractional = 0;
      } else if (cmd === "resume") {
        this.bufferIdx = 0;
        this.energySum = 0;
        this.fractional = 0;
        this.capturing = true;
      }
    };
  }

  flushAndPause() {
    this.capturing = false;
    if (this.bufferIdx > 0) {
      const sampleCount = Math.max(this.bufferIdx, this.minFlushSamples);
      const out = new Int16Array(sampleCount);
      out.set(this.buffer.subarray(0, this.bufferIdx));
      const rms = Math.sqrt(this.energySum / this.bufferIdx);
      const level = Math.min(1, rms * 4.5);
      this.bufferIdx = 0;
      this.energySum = 0;
      this.fractional = 0;
      this.port.postMessage(
        { pcm: out.buffer, level, flushed: true },
        [out.buffer]
      );
      return;
    }
    this.bufferIdx = 0;
    this.energySum = 0;
    this.fractional = 0;
    this.port.postMessage({ pcm: null, level: 0, flushed: true });
  }

  process(inputs) {
    if (!this.capturing) {
      return true;
    }

    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    const mono = input[0];
    let pos = this.fractional;

    while (pos < mono.length) {
      const i = Math.floor(pos);
      const frac = pos - i;
      const a = i === 0 ? this.lastSample : mono[i - 1];
      const b = mono[i];
      const sample = a + (b - a) * frac;
      const clamped = sample < -1 ? -1 : sample > 1 ? 1 : sample;

      this.energySum += clamped * clamped;
      this.buffer[this.bufferIdx++] =
        clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

      if (this.bufferIdx === this.chunkSize) {
        const out = new Int16Array(this.chunkSize);
        out.set(this.buffer);
        const rms = Math.sqrt(this.energySum / this.chunkSize);
        const level = Math.min(1, rms * 4.5);
        this.port.postMessage(
          { pcm: out.buffer, level },
          [out.buffer]
        );
        this.bufferIdx = 0;
        this.energySum = 0;
      }

      pos += this.ratio;
    }

    this.lastSample = mono[mono.length - 1];
    this.fractional = pos - mono.length;
    return true;
  }
}

registerProcessor("${PCM_WORKLET_PROCESSOR_NAME}", NeuroTalkPcm16Processor);
`;
