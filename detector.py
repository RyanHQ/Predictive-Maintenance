"""Experimental V5 detector: fixed 200-sample windows, causal median of 30 MSEs.
Replay clean, continuous raw CSV or monitor a compatible ESP32 CSV serial stream.
Never overwrites model files or calibrates thresholds on test data.
"""
import argparse
import csv
import json
from collections import deque
from datetime import datetime
from pathlib import Path
import math
import time
import threading
import queue
import re
import numpy as np

WINDOW = 200
ROLL = 30
FEATURES = [f'{axis}_{stat}' for axis in ('ax','ay','az') for stat in ('mean','max','min')]
RAW_HEADER = ['timestamp_us','ax','ay','az']
MAX_TIMESTAMP = 2**32 - 1  # ESP32 micros() unsigned 32-bit counter
MAX_LIVE_GAP_US = 10000  # conservative interruption check, not a sampling-rate estimate


SEVERITY_LEVELS = ('NORMAL', 'MODERATE', 'MODERATE ABNORMAL', 'NEED ATTENTION')

def severity_level(score, threshold):
    """Advisory bands only; not validated fault severity classes."""
    if score is None:
        return 'WARMUP'
    if score <= threshold:
        return 'NORMAL'
    if score <= 1.5 * threshold:
        return 'MODERATE'
    if score <= 2.0 * threshold:
        return 'MODERATE ABNORMAL'
    return 'NEED ATTENTION'


def features(samples):
    a = np.asarray(samples, dtype=np.float32).reshape(1, WINDOW, 3)
    return np.stack([a.mean(axis=1), a.max(axis=1), a.min(axis=1)], axis=2).reshape(9)


class RollingDetector:
    def __init__(self, threshold):
        self.threshold = threshold
        self.errors = deque(maxlen=ROLL)
        self.eligible = self.alerts = self.episodes = self.windows = 0
        self.previous_alert = False

    def reset(self):
        self.errors.clear()
        self.previous_alert = False

    def update(self, mse):
        if not math.isfinite(mse) or mse < 0:
            raise ValueError('Invalid reconstruction error')
        self.windows += 1
        self.errors.append(mse)
        if len(self.errors) < ROLL:
            return None, 'WARMUP'
        score = float(np.median(self.errors))
        alert = score > self.threshold
        self.eligible += 1
        self.alerts += int(alert)
        self.episodes += int(alert and not self.previous_alert)
        self.previous_alert = alert
        return score, 'DEVIATION' if alert else 'NORMAL'


def load_predictor(root):
    import joblib
    import onnxruntime as ort
    import pandas as pd
    model_dir = Path(__file__).resolve().parent / 'model'
    scaler = joblib.load(model_dir / 'adxl345_scaler_v5.joblib')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(model_dir / 'adxl345_autoencoder_v5.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
    if getattr(scaler, 'n_features_in_', 9) != 9:
        raise ValueError('Expected the nine-feature V5 scaler.')
    named = getattr(scaler, 'feature_names_in_', None)
    if named is not None and set(named) != set(FEATURES):
        raise ValueError(f'Unexpected V5 scaler columns: {named}')
    def predict(rows):
        x = np.asarray(rows, dtype=np.float32).reshape(-1,9)
        if named is not None:
            x = pd.DataFrame(x, columns=FEATURES)[list(named)]
        scaled = np.asarray(scaler.transform(x), dtype=np.float32)
        reconstructed = np.asarray(model.run(['reconstruction'], {'features': scaled})[0], dtype=np.float32)
        if reconstructed.shape != scaled.shape:
            raise ValueError('Model output does not match V5 input shape.')
        return np.mean(np.square(scaled - reconstructed), axis=1)
    return predict


def parse(row):
    if len(row) != 4:
        raise ValueError('Expected timestamp_us,ax,ay,az')
    if not re.fullmatch(r'[0-9]+', row[0]):
        raise ValueError('Invalid timestamp format')
    t = int(row[0])
    xyz = tuple(float(x) for x in row[1:])
    if t < 0 or not all(map(math.isfinite, xyz)):
        raise ValueError('Invalid sensor record')
    return t, xyz


def serial_lines(ser, seconds, events, stats, stop, stop_file=None):
    """Read serial bytes continuously, preserving line framing independently of inference."""
    pending = bytearray()
    discarding = False
    deadline = time.monotonic() + seconds
    try:
        while not stop.is_set() and time.monotonic() < deadline and not (stop_file and stop_file.exists()):
            chunk = ser.read(min(8192, ser.in_waiting or 1))
            if not chunk:
                continue
            if discarding:
                _, sep, chunk = chunk.partition(b'\n')
                if not sep:
                    continue
                discarding = False
            pending.extend(chunk)
            parts = pending.split(b'\n')
            pending = bytearray(parts.pop())
            if parts:
                events.put(parts)
                stats['peak_batches'] = max(stats['peak_batches'], events.qsize())
            if len(pending) > 4096:
                events.put([b'OVERLONG_LINE: ' + bytes(pending[:128])])
                pending.clear()
                discarding = True
        if pending:
            stats['trailing_bytes'] = len(pending)
    except Exception as exc:
        stats['reader_error'] = repr(exc)
    finally:
        events.put(None)


def command_ack(ser, command, expected, timeout=6.0):
    """Send a newline-terminated firmware command and consume exactly through its ACK."""
    ser.write((command + '\n').encode('ascii'))
    ser.flush()
    deadline = time.monotonic() + timeout
    pending = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read_until(b'\n')
        pending.extend(chunk)
        if pending.endswith(b'\n'):
            line = bytes(pending).strip()
            pending.clear()
            if line == expected:
                return
            if line == b'# ADXL345 NOT FOUND':
                raise RuntimeError('ESP32 reports ADXL345 NOT FOUND. Check sensor wiring.')
        elif len(pending) > 4096:
            pending.clear()
    raise RuntimeError(f'No ESP32 acknowledgement for {command}. Check COM port, baud and uploaded firmware.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path(r'.'))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--csv', type=Path, help='Replay recorded raw CSV')
    mode.add_argument('--port', help='Live serial port, e.g. COM10')
    p.add_argument('--baud', type=int, help='Must match current ESP32 sketch for live mode')
    p.add_argument('--seconds', type=float, default=120, help='Live recording duration (default 120 s)')
    p.add_argument('--threshold', type=float, default=1.0, help='Experimental recalibrated threshold (default 1.0); original model files unchanged')
    p.add_argument('--output-dir', type=Path, help='Dashboard recording directory')
    p.add_argument('--threshold-file', type=Path, help='Optional dashboard threshold control file')
    p.add_argument('--stop-file', type=Path, help='Graceful dashboard stop signal')
    args = p.parse_args()
    if not math.isfinite(args.threshold) or args.threshold <= 0:
        p.error('--threshold must be finite and positive.')
    if args.port and (not args.baud or args.baud <= 0 or args.seconds <= 0):
        p.error('Live mode requires a positive --baud and --seconds.')
    root = args.data_dir
    source = args.csv if args.csv and args.csv.is_absolute() else root / args.csv if args.csv else None
    if source and not source.is_file():
        p.error(f'CSV not found: {source}')
    original_threshold = float((Path(__file__).resolve().parent / 'model' / 'adxl345_rolling_threshold_v5.txt').read_text().strip())
    if not math.isfinite(original_threshold) or original_threshold <= 0:
        raise ValueError('Invalid saved V5 rolling threshold')
    threshold = args.threshold
    predict = load_predictor(root)
    output = args.output_dir or (root / 'V5_ONNX_Replay' / datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run_config.json').write_text(json.dumps({'model': 'V5.1', 'runtime': 'ONNX Runtime CPU', 'threshold': threshold, 'threshold_mode': 'adjustable' if args.threshold_file else 'fixed', 'threshold_note': 'Initial threshold; per-window applied values are recorded in window_scores.csv.', 'severity_rule': 'NORMAL <= T; MODERATE <= 1.5T; MODERATE ABNORMAL <= 2T; NEED ATTENTION > 2T; WARMUP if no median', 'severity_scope': 'advisory error magnitude, not validated fault severity', 'original_threshold': original_threshold, 'window_size': WINDOW, 'rolling_windows': ROLL, 'mode': 'replay' if source else 'live', 'source': str(source) if source else args.port, 'baud': args.baud, 'seconds': args.seconds if args.port else None}, indent=2), encoding='utf-8')
    det = RollingDetector(threshold)
    samples = []
    start_t = prev_t = None
    malformed = resets = raw_count = gaps = outliers = rollovers = 0
    pending = None
    window_elapsed = 0
    rolling_elapsed = deque(maxlen=ROLL)
    quality_resets = 0
    print('=== V5.1 ONNX RUNTIME ROLLING MEDIAN DETECTOR ===', flush=True)
    print(f'200 samples | 30 errors | threshold {threshold:.12g}', flush=True)
    print(f'Original saved threshold: {original_threshold:.12g}; using experimental override.', flush=True)
    print('Experimental operating-condition deviation detector, not a confirmed fault classifier.', flush=True)
    with (output/'window_scores.csv').open('w', newline='') as score_file:
        scores = csv.writer(score_file)
        scores.writerow(['window','timestamp_us','mse','rolling_median','status','threshold','severity','severity_ratio','moderate_abnormal_boundary','need_attention_boundary'])
        score_file.flush()
        def consume(t, xyz, discontinuity=False):
            nonlocal start_t, prev_t, raw_count, resets, gaps, rollovers, window_elapsed, quality_resets
            if prev_t is not None:
                if args.port:
                    delta = (t-prev_t) % (2**32)
                    if discontinuity:
                        samples.clear(); det.reset(); rolling_elapsed.clear(); window_elapsed = 0
                        resets += int(t < prev_t)
                        gaps += int(t >= prev_t)
                        print('Confirmed discontinuity: restarted history.', flush=True)
                    else:
                        rollovers += int(t < prev_t)
                        window_elapsed += delta
                elif t < prev_t:
                    samples.clear(); det.reset(); resets += 1
            if start_t is None:
                start_t = t
            prev_t = t
            raw_count += 1
            samples.append(xyz)
            if len(samples) == WINDOW:
                if args.port:
                    # Provisional duration guard: nominal 200 samples ~0.245 s.
                    # Retain isolated losses but reject overly stretched windows.
                    if window_elapsed > 300000:
                        samples.clear(); det.reset(); rolling_elapsed.clear(); window_elapsed = 0
                        quality_resets += 1
                        return
                    rolling_elapsed.append(window_elapsed)
                    window_elapsed = 0
                    if sum(rolling_elapsed) > 9000000:
                        det.reset(); rolling_elapsed.clear(); quality_resets += 1
                mse = float(predict([features(samples)])[0])
                samples.clear()
                if args.threshold_file:
                    try:
                        requested = float(args.threshold_file.read_text(encoding='utf-8').strip())
                        if math.isfinite(requested) and requested > 0 and requested != det.threshold:
                            det.threshold = requested
                            print(f'Threshold applied at window {det.windows+1}: {requested:.12g}', flush=True)
                    except (OSError, ValueError):
                        pass  # Retain last valid value if control file is temporarily unavailable.
                med, status = det.update(mse)
                scores.writerow([det.windows, t, f'{mse:.9f}', '' if med is None else f'{med:.9f}', status, f'{det.threshold:.12g}', severity_level(med, det.threshold), '' if med is None else f'{med/det.threshold:.12g}', f'{1.5*det.threshold:.12g}', f'{2*det.threshold:.12g}'])
                if args.output_dir and args.port:
                    raw_file.flush(); rejected_file.flush(); score_file.flush()
                if det.windows % 25 == 0:
                    display = f'{len(det.errors)}/{ROLL}' if med is None else f'{med:.6f}'
                    print(f'Window {det.windows:5d} | MSE {mse:.6f} | Median {display} | {status}', flush=True)
                    if args.port: score_file.flush()
        if source:
            print(f'Replay: {source}', flush=True)
            with source.open(newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or not set(RAW_HEADER).issubset(reader.fieldnames):
                    raise ValueError(f'CSV must contain {RAW_HEADER}')
                for row in reader:
                    try:
                        t, xyz = parse([row[c] for c in RAW_HEADER])
                    except (TypeError, ValueError, KeyError) as exc:
                        raise ValueError(f'Bad raw CSV row {reader.line_num}: {exc}') from exc
                    if t > MAX_TIMESTAMP or any(abs(v) > 2.01 for v in xyz):
                        raise ValueError(f'Out-of-range CSV row {reader.line_num}')
                    if prev_t is not None and not 0 < t-prev_t <= MAX_LIVE_GAP_US:
                        raise ValueError(f'Replay requires clean monotonic timestamps; interruption at row {reader.line_num}. Review logs before using results.')
                    consume(t, xyz)
        else:
            import serial
            print(f'Live: {args.port}, {args.baud} baud; Ctrl+C stops recording.', flush=True)
            events = queue.Queue()
            stats = {'peak_batches': 0, 'trailing_bytes': 0}
            stop = threading.Event()
            with (output/'raw_live.csv').open('w',newline='') as raw_file, \
                 (output/'serial_rejects.csv').open('w',newline='') as rejected_file, \
                 serial.Serial(args.port,args.baud,timeout=0.05) as ser:
                raw = csv.writer(raw_file)
                rejected = csv.writer(rejected_file)
                raw.writerow(RAW_HEADER)
                rejected.writerow(['reason','raw_bytes_repr'])
                time.sleep(2)
                ser.reset_input_buffer()
                # The uploaded ESP32 firmware waits for START. Establish a clean
                # stream boundary even if a previous session left it streaming.
                command_ack(ser, 'STOP', b'# STREAM STOPPED')
                command_ack(ser, 'START', b'# STREAM STARTED')
                print('ESP32 acknowledged START; recording begins.', flush=True)
                reader = threading.Thread(target=serial_lines,
                                          args=(ser,args.seconds,events,stats,stop,args.stop_file),
                                          daemon=True)
                reader.start()
                try:
                    while True:
                        batch = events.get()
                        if batch is None:
                            break
                        for line in batch:
                            if line.startswith(b'#'):
                                if line.startswith(b'# READY'):
                                    samples.clear(); det.reset(); rolling_elapsed.clear(); window_elapsed = 0
                                    prev_t = None; pending = None; resets += 1
                                continue
                            try:
                                t, xyz = parse(line.decode('ascii').strip().split(','))
                                if t > MAX_TIMESTAMP:
                                    raise ValueError('Timestamp exceeds uint32 range')
                                if not re.fullmatch(rb'[0-9]+,[-+]?[0-9]+\.[0-9]{4},[-+]?[0-9]+\.[0-9]{4},[-+]?[0-9]+\.[0-9]{4}', line.strip()):
                                    raise ValueError('Unexpected CSV record format')
                                if any(abs(v)>2.01 for v in xyz):
                                    raise ValueError('Outside configured sensor range')
                            except (UnicodeError, ValueError) as exc:
                                malformed += 1
                                rejected.writerow([str(exc),repr(line)])
                                continue
                            # Hold suspicious timestamp until the next valid line.
                            if pending is not None:
                                pt, px, pl = pending
                                pending = None
                                if 0 < (t-prev_t) % (2**32) <= MAX_LIVE_GAP_US:
                                    outliers += 1
                                    rejected.writerow(['Isolated timestamp outlier',repr(pl)])
                                elif 0 < (t-pt) % (2**32) <= MAX_LIVE_GAP_US:
                                    rejected.writerow(['Confirmed discontinuity (retained)',repr(pl)])
                                    raw.writerow([pt,*px]); consume(pt,px,True)
                                else:
                                    outliers += 1
                                    rejected.writerow(['Unconfirmed timestamp',repr(pl)])
                            if prev_t is not None:
                                delta = (t-prev_t) % (2**32)
                                if delta == 0:
                                    outliers += 1
                                    rejected.writerow(['Duplicate timestamp',repr(line)])
                                    continue
                                if delta > MAX_LIVE_GAP_US:
                                    pending = (t,xyz,line)
                                    continue
                            raw.writerow([t,*xyz]); consume(t,xyz)
                    if pending is not None:
                        outliers += 1
                        rejected.writerow(['Unconfirmed final timestamp',repr(pending[2])])
                except KeyboardInterrupt:
                    print('\nRecording stopped by user; queued data may remain.')
                finally:
                    stop.set()
                    reader.join(timeout=2)
                    try:
                        ser.write(b'STOP\n')
                        ser.flush()
                    except Exception as exc:
                        print(f'Could not send STOP: {exc}', flush=True)
            print(f"Peak queued serial batches: {stats['peak_batches']}")
            print(f"Trailing partial bytes discarded: {stats['trailing_bytes']}")
            if stats.get('reader_error'):
                print(f"Serial reader error: {stats['reader_error']}")
    print('\n=== SUMMARY ===')
    print(f'Raw samples: {raw_count}; complete windows: {det.windows}; eligible windows: {det.eligible}')
    rate = f'{100*det.alerts/det.eligible:.2f}%' if det.eligible else 'N/A (insufficient data)'
    print(f'DEVIATION: {det.alerts}/{det.eligible} ({rate}); episodes: {det.episodes}')
    print(f'Malformed serial lines: {malformed}; rejected timestamp outliers: {outliers}')
    print(f'Confirmed backward resets: {resets}; confirmed forward gaps > 10 ms: {gaps}; rollovers: {rollovers}; quality resets: {quality_resets}')
    if det.windows: print(f'Classification coverage: {100*det.eligible/det.windows:.2f}%')
    if resets == 0 and rollovers == 0 and start_t is not None and prev_t > start_t:
        print(f'Recorded sample throughput: {(raw_count-1)*1e6/(prev_t-start_t):.2f} Hz')
    print(f'Saved: {output}')
    if malformed or outliers or resets or gaps or quality_resets:
        print('Data quality notice: rejected records logged; review coverage before interpreting results.')
    if not det.eligible:
        print('No classification result: fewer than 30 consecutive complete windows.')

if __name__ == '__main__':
    main()
