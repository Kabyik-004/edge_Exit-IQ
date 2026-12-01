# Real-Time AI Fire Detection and Alert System

An edge-AI fire detection prototype powered by Raspberry Pi 5, a camera module, a TensorFlow Lite object detection model and an Arduino Uno alarm interface. The system processes live camera frames locally, identifies possible flames, displays detection bounding boxes and generates a digital GPIO signal for an external alarm controller. A Flask-based streaming interface is designed to extend monitoring to a web dashboard.

**Project status:** Live camera inference and candle-flame detection demonstrated on Raspberry Pi 5. GPIO control is integrated in the Python script; electrical output, Arduino alarm and end-to-end dashboard operation still require verification.

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [System architecture](#system-architecture)
- [Hardware requirements](#hardware-requirements)
- [Software stack](#software-stack)
- [Model specifications](#model-specifications)
- [Repository structure](#repository-structure)
- [Installation and setup](#installation-and-setup)
- [Running live fire detection](#running-live-fire-detection)
- [GPIO and Arduino integration](#gpio-and-arduino-integration)
- [Web dashboard integration](#web-dashboard-integration)
- [Testing and observed results](#testing-and-observed-results)
- [Troubleshooting](#troubleshooting)
- [Limitations and safety](#limitations-and-safety)
- [Future improvements](#future-improvements)
- [Publishing and licensing](#publishing-and-licensing)
- [References](#references)

## Overview

Traditional smoke and heat sensors detect physical changes in their surroundings. This project explores a complementary approach: using computer vision to detect visible signs of fire within a camera's field of view. Inference is performed directly on the Raspberry Pi instead of sending images to a remote AI service.

The Raspberry Pi handles image acquisition, preprocessing, model inference, postprocessing and alarm signal generation. A separately powered and independently programmed Arduino Uno is intended to receive the digital trigger and execute its own alarm routine. A browser dashboard can additionally display annotated video and detection telemetry over the local network.

The project is intended for embedded AI, IoT and computer vision experimentation, not as a replacement for certified fire detection equipment.

## Features

- Live camera capture using Picamera2 and libcamera.
- On-device TensorFlow Lite inference using the CPU XNNPACK delegate.
- Real-time bounding boxes, detection scores and FPS display using OpenCV.
- Configurable detection confidence threshold and duplicate-box suppression (NMS).
- BCM GPIO17 digital output with consecutive-frame filtering to reduce alarm flicker.
- Independent Arduino alarm controller interface (hardware integration pending).
- Proposed local web API for MJPEG video, server-sent events and snapshots.
- Python virtual environment setup that preserves Raspberry Pi OS camera dependencies.
- No internet connection required for local inference or GPIO control once dependencies and model are installed.

## System architecture

```mermaid
flowchart TD
    A[OV5647 Camera Module] --> B[Picamera2 on Raspberry Pi 5]
    B --> C[RGB conversion and normalization]
    C --> D[TensorFlow Lite model]
    D --> E[Confidence filtering and NMS]
    E --> F[OpenCV live preview]
    E --> G[Consecutive-frame alarm logic]
    G --> H[GPIO17 digital output]
    H --> I[3.3V to 5V interface]
    I --> J[Arduino Uno]
    J --> K[Buzzer or alarm driver]
    E -. Planned integration .-> L[Flask streaming API]
    L -. MJPEG and SSE .-> M[Web dashboard]
```

The diagram shows the intended complete system. The current Flask example is a separate camera/inference program and does **not** yet include GPIO control. To operate streaming and the physical alarm simultaneously, integrate the GPIO logic into the server's single inference loop; do not run two programs that independently open the same camera.

### Processing pipeline

1. Capture a frame at 640 × 640 pixels using Picamera2.
2. Convert the configured three-channel camera buffer from BGR to RGB for inference.
3. Convert pixel values to `float32`, normalize to `[0, 1]` and add the batch dimension.
4. Run the TensorFlow Lite interpreter.
5. Read the model's detection output, filter candidates by score and apply Non-Maximum Suppression (NMS).
6. Draw bounding boxes and scores on the frame.
7. Update the GPIO alarm state after the configured number of consecutive frames.
8. In the proposed dashboard mode, encode annotated frames as JPEG and publish detection metadata over HTTP.

## Hardware requirements

| Component | Purpose | Status |
| --- | --- | --- |
| Raspberry Pi 5 | Camera processing, AI inference and GPIO | Used |
| OV5647 camera module | Live image acquisition | Used; sensor confirmed in logs |
| Compatible Pi 5 camera ribbon cable | CSI camera connection | Required |
| Raspberry Pi power supply and storage | Power and OS | Required |
| Arduino Uno | Independent alarm controller | Planned connection |
| 3.3 V to 5 V logic interface or optocoupler | Safe signal transfer between boards | Recommended; pending |
| Buzzer / siren and appropriate driver | Audible alarm | Pending |
| Jumper wires and suitable resistors | Signal connections | Required for hardware integration |
| Multimeter or logic probe | GPIO verification | Recommended |
| Laptop/PC or phone on local network | Web dashboard client | Dashboard integration pending |

## Software stack

| Technology | Role |
| --- | --- |
| Raspberry Pi OS, 64-bit | Host operating environment |
| Python 3.11 | Application development |
| Picamera2 / libcamera | Camera capture |
| TensorFlow Lite (`tflite-runtime`) | Model inference |
| NumPy | Tensor and image processing |
| OpenCV | Frame conversion, bounding boxes and preview |
| GPIO Zero / lgpio | Raspberry Pi GPIO output |
| Arduino IDE / C++ | Alarm controller firmware |
| Flask / Flask-CORS | Proposed streaming HTTP API |
| MJPEG / Server-Sent Events (SSE) | Video and real-time telemetry delivery |
| HTML / JavaScript or existing frontend | Dashboard presentation |

The working Python environment reported OpenCV `4.11.0.86`, NumPy `1.24.2`, Picamera2 `0.3.31` and libcamera `0.5.2`. The exact TensorFlow Lite runtime version was not recorded.

## Model specifications

| Property | Value |
| --- | --- |
| Model file | `best_float32.tflite` |
| Task | Visible fire detection |
| Model format | TensorFlow Lite |
| Input tensor | `[1, 640, 640, 3]` |
| Input datatype | `float32` |
| Output tensor | `[1, 6, 8400]` |
| Output datatype | `float32` |
| Candidate count | 8,400 |
| Input preprocessing | RGB, normalized to `[0, 1]` |
| Inference backend | CPU / XNNPACK |
| Interpreter threads | 2 in the current script |
| Default alarm confidence threshold | 0.25 |
| Default drawing threshold | 0.10 |
| NMS IoU threshold | 0.45 |

### Output decoding

The working decoder transposes the output to an `8400 × 6` matrix. It interprets the first four channels as normalized center-based bounding boxes and uses the fifth channel (index `4`) directly as the fire detection score. Multiplying the last two channels together suppressed detections during testing.

This is consistent with a possible modern YOLO-style raw detection head, where the first four channels encode boxes and the remaining channels encode class scores. The actual model architecture, exporter, complete class mapping, training dataset and evaluation metrics have not been independently confirmed. The variable named `obj` in the current script is therefore best understood as the **observed fire-score channel**, not necessarily a separate objectness output. Confirm the class mapping against the model's export metadata or original training configuration before deploying the system.

## Repository structure

Suggested layout using the scripts developed for this project:

```text
fire-detection-system/
├── README.md
├── best_float32.tflite       # Trained model, if redistribution is permitted
├── preview.py               # Basic live camera preview
├── live_tflite.py           # Live inference; current GPIO-enabled version
├── live_tflite_server.py    # Proposed Flask video and telemetry server
├── arduino/                 # Add independently programmed Uno sketch here
├── frontend/                # Add existing dashboard source here, if applicable
└── .gitignore
```

The repository tree is a proposed organization, not a claim that every listed file is already committed. If the GPIO-enabled script is saved as `live_tflite_gpio.py`, use that filename instead. Place the model next to the Python scripts or update `MODEL_PATH` accordingly.

## Installation and setup

### 1. Prepare the Raspberry Pi

Connect the camera ribbon cable with the Pi powered off. Boot Raspberry Pi OS and check camera detection:

```bash
rpicam-hello --list-cameras
rpicam-hello -t 0
```

Press `Ctrl+C` to stop the preview. The second command requires a suitable local preview environment. Modern Raspberry Pi OS uses `rpicam-*` commands rather than the older `libcamera-*` command names.

Check the existing system packages before installing anything:

```bash
/usr/bin/python3 -c 'from picamera2 import Picamera2; print("Picamera2 available")'
/usr/bin/python3 -c 'from gpiozero import DigitalOutputDevice; print("GPIO Zero available")'
```

If dependencies are missing, install them only with the device owner's permission:

```bash
sudo apt update
sudo apt install python3-venv python3-picamera2 python3-libcamera \
    python3-gpiozero python3-lgpio rpicam-apps
```

### 2. Create the virtual environment

```bash
python3 -m venv --system-site-packages ~/camenv2
source ~/camenv2/bin/activate
```

The `--system-site-packages` option exposes the operating system's camera bindings to the virtual environment. It does not fully isolate those inherited packages, but pip-installed dependencies remain local to the environment when installed without `sudo`.

### 3. Install Python dependencies

```bash
python -m pip install 'numpy>=1.24,<2' opencv-python==4.11.0.86 tflite-runtime
```

For the optional dashboard server:

```bash
python -m pip install flask flask-cors
```

Avoid installing unpinned newer OpenCV builds or full TensorFlow into the tested environment without checking dependencies. An earlier installation upgraded NumPy to `2.2.6` and broke the system `simplejpeg` binary used by Picamera2. OpenCV `4.11.0.86` with the system NumPy `1.24.2` restored camera operation.

### 4. Verify dependencies

```bash
python -c 'import cv2, numpy; from picamera2 import Picamera2; from tflite_runtime.interpreter import Interpreter; from gpiozero import DigitalOutputDevice; print("Imports successful", cv2.__version__, numpy.__version__)'
```

### 5. Prepare project files

Copy the Python scripts and the model into the project directory. For the original setup, they were placed on the Pi's Desktop:

```bash
cd ~/Desktop
ls -lh best_float32.tflite live_tflite.py
```

## Running live fire detection

Activate the working environment and run the script from the directory containing the model:

```bash
source ~/camenv2/bin/activate
cd ~/Desktop
python live_tflite.py
```

Expected behaviour:

- A window displays the live camera view with bounding boxes when the model detects a target.
- The terminal prints the input and output tensor shapes, scoring mode and periodic detection diagnostics.
- The preview reports detection count, threshold, FPS and alarm state.
- GPIO17 is commanded HIGH when the alarm condition is satisfied and LOW after the clear condition is satisfied.

The OpenCV window requires a graphical desktop or appropriately configured remote display. For headless use, the proposed browser streaming server is an alternative.

### Keyboard controls

| Key | Action |
| --- | --- |
| `q` | Stop the program and release camera resources |
| `[` | Lower alarm confidence threshold |
| `]` | Increase alarm confidence threshold |
| `1` | Use channel 4 directly (the working fire score mode) |
| `2` | Multiply channels 4 and 5 (diagnostic mode; suppressed detections in testing) |
| `3` | Use channel 5 (diagnostic mode; class identity not verified) |

Use mode `1` for the demonstrated fire detection behaviour. The other modes are for debugging, not validated alarm settings. If the threshold is lowered below the fixed drawing threshold, the decoder may still discard candidates below the drawing threshold; align both thresholds if changing the intended alarm sensitivity.

## GPIO and Arduino integration

### GPIO output specification

| Raspberry Pi signal | Physical header pin | Behaviour |
| --- | --- | --- |
| BCM GPIO17 | 11 | Digital fire-alarm trigger |
| GND | 6 (or another GND pin) | Signal reference for non-isolated wiring |

The Pi outputs approximately 3.3 V for HIGH and 0 V for LOW. The Uno has its own power supply and firmware; the Pi is only responsible for delivering the trigger signal.

### Alarm filtering

```python
from gpiozero import DigitalOutputDevice

alarm_out = DigitalOutputDevice(17, active_high=True, initial_value=False)
CONF_TH = 0.25
POS_FRAMES_REQ = 3
NEG_FRAMES_REQ = 5
```

| Detection condition | GPIO command |
| --- | --- |
| Initial / idle state | LOW |
| Fire score at or above threshold for 3 consecutive frames | HIGH |
| Fewer than 5 consecutive clear frames after activation | Remain HIGH |
| 5 consecutive clear frames | LOW |
| Normal application cleanup | Command LOW, then release pin |

The delay is measured in processed frames, not fixed seconds, so it varies with inference speed. Ensure the program uses `try/finally` to clean up the camera and GPIO on normal exit or handled exceptions. Power loss, crashes and system freezes are not covered by this mechanism.

### Safe electrical interface

A suitable **non-inverting 3.3 V-to-5 V logic buffer with powered-off protection** is recommended for separately powered boards. Select a part or module rated for both logic levels and the intended power sequencing. For a non-isolated interface, share ground between the boards.

```text
Raspberry Pi 5                         Arduino Uno
(separate power)                       (separate power)

GPIO17 (pin 11) --> Logic interface --> D2 (INPUT)
GND (pin 6) -------------------------- GND
                                         |
                                   Independent firmware
                                         |
                                   Alarm driver / buzzer
```

Configure the interface to provide a defined idle LOW at Arduino D2 (for example, an appropriate 10 kΩ pull-down where supported). A direct 3.3 V signal may be recognized by a standard 5 V Uno in bench tests, but margin and power sequencing must be considered; a series resistor plus pull-down can further reduce the HIGH voltage. Do not rely on a direct connection for a dependable alarm system.

- Never connect an Arduino 5 V output or its internal 5 V pull-up directly to Raspberry Pi GPIO.
- Do not join the boards' 5 V power rails when they are independently powered.
- An optocoupler is an alternative for isolation; a typical open-collector output produces an active-LOW Uno signal and requires matching Arduino firmware. For true isolation, do not join the isolated grounds.
- Do not power an unknown buzzer, siren or relay coil directly from a Pi GPIO. Use a rated transistor/MOSFET driver and suitable supply; add flyback protection for inductive loads.
- Verify the final wiring and signal levels before connecting either board.

### Example Arduino receiver sketch

This is a reference sketch for an active-HIGH buffered signal. The Arduino may instead run its existing independent alarm program.

```cpp
const int FIRE_PIN = 2;
const int ALARM_PIN = 8;

void setup() {
  pinMode(FIRE_PIN, INPUT);  // externally defined idle LOW
  pinMode(ALARM_PIN, OUTPUT);
  digitalWrite(ALARM_PIN, LOW);
  Serial.begin(9600);
}

void loop() {
  bool fireDetected = digitalRead(FIRE_PIN) == HIGH;
  digitalWrite(ALARM_PIN, fireDetected ? HIGH : LOW);
}
```

Arduino D8 should drive an appropriate alarm driver or a compatible low-current device; the sketch assumes active-HIGH alarm hardware. It is not suitable for a passive buzzer without a tone-generation routine.

### Verify GPIO without the Arduino

While the detection script is running, open another terminal and inspect the pin without taking control of it:

```bash
watch -n 0.5 pinctrl get 17
```

Look for `hi` when the alarm is active and `lo` when it is inactive. Do not use `gpioset`, `pinctrl set` or a second GPIO output program while the detection process owns this pin.

For physical verification, measure DC voltage between header pin 11 and ground with a multimeter. Expect approximately 3.3 V while active and 0 V while inactive. Software status alone does not verify voltage under load or Arduino reception.

With the detection program stopped, a standalone GPIO test can be performed using:

```python
from gpiozero import DigitalOutputDevice
from time import sleep

with DigitalOutputDevice(17, initial_value=False) as pin:
    try:
        while True:
            pin.on()
            print("GPIO17 HIGH")
            sleep(2)
            pin.off()
            print("GPIO17 LOW")
            sleep(2)
    finally:
        pin.off()
```

## Web dashboard integration

The proposed Flask server exposes annotated video and detection metadata over the local network. The frontend does not need to perform model inference itself.

```mermaid
flowchart LR
    A[Camera and TFLite inference] --> B[Latest annotated JPEG]
    A --> C[Latest detection JSON]
    B --> D[MJPEG /video]
    C --> E[SSE /events]
    D --> F[Browser dashboard]
    E --> F
```

### Start the streaming prototype

Stop the local preview first to release the camera:

```bash
source ~/camenv2/bin/activate
cd ~/Desktop
python live_tflite_server.py
```

Find the Pi's local IP address:

```bash
hostname -I
```

The server example listens on port `5000`. Use the Pi's LAN IP address from a device on the same network, e.g. `http://192.168.1.50:5000/video` (example address only).

### API endpoints

| Method | Endpoint | Response |
| --- | --- | --- |
| GET | `/video` | Multipart MJPEG live video with bounding boxes |
| GET | `/events` | Server-Sent Events carrying detection JSON |
| GET | `/snapshot.jpg` | Most recent annotated JPEG image |
| GET | `/health` | Basic server/model configuration response |

The current `/health` example is only a basic endpoint; it does not independently prove that the inference thread is healthy or producing fresh frames.

### Sample detection event

Illustrative data, not a recorded test event:

```json
{
  "ts": 1780000000.0,
  "detections": [
    {"x1": 210, "y1": 180, "x2": 310, "y2": 340, "score": 0.86}
  ],
  "det_count": 1,
  "max_score": 0.86,
  "fps": 4.5
}
```

`ts` is Unix time in seconds. Box coordinates are pixels in the streamed image. `det_count` includes boxes above the drawing threshold, so a nonzero count is not necessarily an active alarm. The FPS shown here is illustrative; actual measured FPS has not been reported. The current API does not publish GPIO state. For a unified alarm dashboard, add explicit fields such as `fire_detected`, `alarm_active`, `gpio_level` and `last_frame_at` from the same processing loop.

### Connect the existing frontend

The following minimal browser example can be adapted to an existing HTML or JavaScript frontend. Replace the sample IP address with the Pi's LAN address.

```html
<img id="camera" alt="Live fire detection camera" width="480">
<p id="connection">Connecting...</p>
<p>Detections: <span id="count">-</span></p>
<p>Highest detection score: <span id="score">-</span></p>
<p>Inference FPS: <span id="fps">-</span></p>

<script>
  const baseUrl = 'http://192.168.1.50:5000';
  document.getElementById('camera').src = `${baseUrl}/video`;
  const events = new EventSource(`${baseUrl}/events`);
  let lastMessage = 0;

  events.onmessage = (event) => {
    const data = JSON.parse(event.data);
    lastMessage = Date.now();
    document.getElementById('connection').textContent = 'Receiving frames';
    document.getElementById('count').textContent = data.det_count;
    document.getElementById('score').textContent =
      (data.max_score * 100).toFixed(1) + '%';
    document.getElementById('fps').textContent = data.fps.toFixed(1);
  };

  events.onerror = () => {
    document.getElementById('connection').textContent = 'Disconnected';
  };

  setInterval(() => {
    if (lastMessage && Date.now() - lastMessage > 5000) {
      document.getElementById('connection').textContent = 'Data stale';
      document.getElementById('count').textContent = '-';
      document.getElementById('score').textContent = '-';
      document.getElementById('fps').textContent = '-';
    }
  }, 1000);

  window.addEventListener('pagehide', () => events.close());
</script>
```

For a public or HTTPS-hosted dashboard, an unauthenticated LAN HTTP endpoint is not an appropriate deployment architecture. Browser mixed-content/private-network restrictions and network reachability may prevent direct access. Use an authenticated HTTPS gateway, private VPN or appropriately secured backend relay. Restrict allowed origins, apply authentication and avoid publicly exposing the Pi's development server or camera feed. The Flask example with permissive CORS is for controlled local testing only.

## Testing and observed results

### Demonstrated inference behaviour

The Raspberry Pi successfully loaded the model using the XNNPACK CPU delegate, recognized the OV5647 camera and processed live 640 × 640 three-channel frames. A candle flame was detected and a bounding box appeared on the live preview.

Representative excerpts from the reported console logs:

```text
[dbg] mode=obj thr=0.25 max_obj=0.003 max(obj*cls)=0.000 dets=0
[dbg] mode=obj thr=0.25 max_obj=0.668 max(obj*cls)=0.000 dets=1
[dbg] mode=obj thr=0.25 max_obj=0.860 max(obj*cls)=0.001 dets=1
[dbg] mode=obj thr=0.25 max_obj=0.824 max(obj*cls)=0.000 dets=1
[dbg] mode=obj thr=0.25 max_obj=0.000 max(obj*cls)=0.000 dets=0
```

In this demonstration, the score increased when fire was detected and dropped after the target was no longer detected. The highest score in the supplied log was `0.860` (86%). This is a model detection score, **not** a measured accuracy rate or a calibrated probability of fire.

### Validation checklist

| Test | Status |
| --- | --- |
| Picamera2 import and camera initialization | Passed in reported tests |
| Live camera preview | Passed in reported tests |
| TFLite model loading and inference | Passed in reported tests |
| Candle flame bounding box | Demonstrated |
| Low scores / no boxes in observed no-detection frames | Demonstrated |
| GPIO setup and command logic | Integrated in code; program ran |
| GPIO voltage changes with detections | Pending physical measurement |
| Arduino receives trigger and activates alarm | Pending end-to-end test |
| Flask video / SSE and existing dashboard | Example provided; testing pending |
| False positives, missed detections and long-run stability | Pending |

Before evaluating a hardware alarm, use safe prerecorded test footage or a suitable display where possible. Compare positive and negative images, different lighting conditions and common visual distractors. Log timestamps, detection scores, alarm state changes and GPIO measurements. Do not create uncontrolled flames or leave flames unattended for testing.

## Troubleshooting

| Problem | Resolution |
| --- | --- |
| `libcamera-still: command not found` | Use modern `rpicam-hello` or `rpicam-still` on supported Raspberry Pi OS releases. |
| `ModuleNotFoundError: picamera2` | Check system package installation and use a venv with `--system-site-packages`. |
| `numpy.dtype size changed` | Restore a compatible NumPy 1.x / OpenCV environment; avoid the NumPy 2.x ABI mismatch with the inherited `simplejpeg` package. |
| `Got 4 but expected 3` | Explicitly configure Picamera2 `format: RGB888`, then convert the three-channel BGR array to RGB for inference. |
| `only size-1 arrays can be converted to Python scalars` | Decode the full `[1,6,8400]` detection tensor rather than converting it to a scalar. |
| No boxes with `obj * cls` | Use the demonstrated score channel 4 directly (mode 1); verify model metadata before changing semantics. |
| Camera opens but no visible window | Use a graphical desktop or a configured remote display; plain SSH does not provide one. |
| Boxes visible but no GPIO HIGH | Check alarm threshold, consecutive positive frames, BCM numbering, and `pinctrl get 17`. |
| GPIO backend error | Check GPIO Zero / lgpio availability and permissions on the Pi 5. |
| Camera busy when running server | Stop the local inference script; use a single camera owner. |
| Browser cannot reach Pi | Verify LAN IP, port, firewall, network isolation and browser security restrictions. |
| Dashboard shows old data | Check inference thread health and timestamps; distinguish stale/offline from no detection. |

## Limitations and safety

This is a proof-of-concept, not a certified fire alarm or life-safety system. A camera may miss flames outside its field of view, obscured by objects, or in difficult lighting. Reflections, warm lights and other visual patterns can cause false detections. A no-detection state does not establish that an area is safe.

The model's dataset, accuracy, precision, recall, mAP, class definitions and operating performance across varied environments have not been established here. The demonstrated candle test does not establish dependable detection of all fires. GPIO LOW on process exit, power failure or a fault may be indistinguishable from normal idle to the Uno; an independent watchdog, heartbeat and fault state are needed for more dependable operation. Keep approved smoke/heat alarms and conventional fire-safety measures in place.

## Future improvements

- Verify the exported model metadata, labels and output tensor decoding against the training pipeline.
- Build and test the separately powered Arduino alarm interface with measured GPIO signals.
- Combine video streaming, GPIO control and telemetry into a single inference process.
- Add explicit alarm/fault/connection states, heartbeat and stale-frame detection.
- Add event logging, timestamps, snapshots and historical dashboard charts.
- Evaluate precision, recall, false-alarm rate, latency and FPS using a labeled test dataset.
- Experiment with model quantization and acceleration after establishing baseline correctness.
- Add optional MQTT/WebSocket integration, secured remote notifications and authentication.
- Add watchdog recovery, controlled startup and fault handling with hardware supervision.
- Consider multi-camera or complementary smoke/heat sensing for research validation.

## Publishing and licensing

Before publishing, add the actual source scripts and dashboard code, remove local credentials, private addresses and device-specific paths, and verify that the model and training data can legally be redistributed. If model distribution is restricted, provide instructions to obtain it separately instead of committing the weights.

Suggested `.gitignore`:

```gitignore
camenv*/
.venv/
__pycache__/
*.py[cod]
.env
.env.*
!.env.example
*.log
fire_*.jpg
captures/
```

Add `best_float32.tflite` to `.gitignore` if it cannot be redistributed. Select an appropriate project license only after verifying ownership and the licenses of model weights, training data and third-party code. No project license has been specified yet; this README does not grant one.

## References

- [Raspberry Pi camera software documentation](https://www.raspberrypi.com/documentation/accessories/camera-software.html)
- [Raspberry Pi hardware and GPIO documentation](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html)
- [Picamera2 source and documentation](https://github.com/raspberrypi/picamera2)
- [GPIO Zero output device documentation](https://gpiozero.readthedocs.io/en/stable/api_output.html)
- [GPIO Zero installation documentation](https://gpiozero.readthedocs.io/en/stable/installing.html)
- [Ultralytics export documentation — reference for possible detection tensor layouts](https://docs.ultralytics.com/modes/export)
- [TensorFlow Lite / LiteRT documentation](https://ai.google.dev/edge/litert)
- [OpenCV documentation](https://docs.opencv.org/)
- [Flask documentation](https://flask.palletsprojects.com/)

---

An embedded computer vision prototype combining edge AI, hardware signaling and IoT dashboard monitoring for fire detection research.
