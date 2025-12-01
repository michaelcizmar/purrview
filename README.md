# Cat Detection Recording System

A Raspberry Pi application that monitors an infrared camera and automatically records video when cats are detected.

## Hardware Requirements

- **Raspberry Pi 4** running Raspberry Pi OS (Bookworm, 64-bit)
- **Infrared-capable camera** accessible via picamera2
  - Examples: Raspberry Pi Camera Module 2 NoIR, Raspberry Pi Camera Module (with IR filter removed), USB cameras supported by libcamera
- **picamera2** library installed (see Installation section)
- Camera must be accessible through picamera2 (use `ripcam-hello --list-cameras` to verify camera detection)
- **IR illumination** (IR LEDs or IR illuminator) - Required for actual infrared vision in low-light conditions

## Features

- Continuous monitoring of IR camera feed
- Real-time cat detection using YOLOv8n (nano) model
- Automatic 60-second video recording when cats are detected
- Configurable detection threshold, resolution, and FPS
- Optional preview window with bounding boxes
- Standard Python logging with configurable log levels
- CPU-optimized for Raspberry Pi performance

## Installation

1. **Install system dependencies** (picamera2):

```bash
sudo apt update
sudo apt install python3-picamera2
```

**Important:** picamera2 must be installed via `apt` (not pip) because it requires system libraries (`libcap-dev`). The pip installation will fail without these dependencies.

2. **Create a virtual environment** (recommended):

**Option A: Use system-site-packages** (recommended for picamera2):

```bash
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

This allows the venv to access system-installed packages like picamera2.

**Option B: Standard venv** (requires installing picamera2 in venv):

```bash
python3 -m venv venv
source venv/bin/activate
sudo apt install libcap-dev  # Required for pip install
pip install picamera2
```

3. **Install Python dependencies**:

```bash
pip install -r requirements.txt
```

**Important:** The `requirements.txt` pins numpy to version 1.24.2 to match the system numpy used by picamera2. This prevents binary incompatibility errors.

If you get a numpy compatibility error (`ValueError: numpy.dtype size changed`), it means your system numpy version differs. Fix it by:

```bash
# Check system numpy version
python3 -c "import numpy; print(numpy.__version__)"

# Uninstall current numpy in venv
pip uninstall numpy -y

# Install matching version (replace X.X.X with the version shown above)
pip install numpy==X.X.X

# Then install remaining dependencies
pip install -r requirements.txt
```

Alternatively, install picamera2 in the venv to avoid version conflicts entirely:

```bash
sudo apt install libcap-dev
pip install picamera2
pip install -r requirements.txt
```

Note: The first run will download the YOLOv8n model (~6MB) automatically.

## Configuration

The application uses a YAML configuration file (`config.yaml`) for default settings. CLI arguments override YAML values, providing flexibility.

### Configuration File

Create or edit `config.yaml` in the project root:

```yaml
# Detection settings
detection:
  threshold: 0.5  # Confidence threshold for cat detection (0.0-1.0)
  model_size: 640  # Input size for YOLO model (smaller = faster but less accurate)

# Camera settings
camera:
  device: "0"  # Camera index for picamera2 (0 = first camera, use libcamera-hello --list-cameras to find available cameras)
  fps: 10  # Target frames per second
  resolution:
    width: 640
    height: 480
  # Optional: Camera controls for IR/low-light optimization
  # Uncomment and adjust values as needed for your IR camera setup
  # controls:
  #   ExposureTime: 10000  # Exposure time in microseconds (optional)
  #   AnalogueGain: 2.0    # Analogue gain multiplier (optional)
  #   AeEnable: true        # Auto-exposure enable/disable (optional)

# Recording settings
recording:
  duration_seconds: 60  # Recording duration when cat is detected
  output_dir: "recordings"  # Directory to save recordings
  # Path formats supported:
  #   - Relative: "recordings" (saves to ./recordings)
  #   - Absolute: "/home/pi/cat_videos" (saves to /home/pi/cat_videos)
  #   - Home expansion: "~/cat_recordings" (expands ~ to home directory)

# Model settings
model:
  name: "yolov8n.pt"  # YOLOv8 nano model file
  cat_class_id: 15  # COCO dataset class ID for "cat"
```

If `config.yaml` is missing, the application will use hardcoded defaults and log a warning.

### Camera Controls (Optional)

For IR cameras or low-light scenarios, you can optionally configure camera controls in `config.yaml`:

- **`ExposureTime`**: Manual exposure time in microseconds. Lower values = faster exposure (less motion blur), higher values = brighter image (more motion blur). Leave commented for auto-exposure.
- **`AnalogueGain`**: Analogue gain multiplier. Higher values = brighter image but more noise. Typical range: 1.0-8.0. Leave commented for auto-gain.
- **`AeEnable`**: Enable/disable auto-exposure. Set to `false` to use manual `ExposureTime` and `AnalogueGain`. Default: `true` (auto-exposure enabled).

**Example for IR/low-light optimization:**

```yaml
camera:
  controls:
    ExposureTime: 20000  # 20ms exposure (good for low-light)
    AnalogueGain: 4.0    # Higher gain for brighter image
    AeEnable: false      # Disable auto-exposure to use manual settings
```

**Note**: Camera controls are optional. The camera works fine with default auto-exposure settings. Only configure these if you need specific optimization for IR/low-light scenarios.

### Custom Config File

Use a different config file with `--config-file`:

```bash
python main.py --config-file /path/to/custom_config.yaml
```

## Usage

### Basic Usage

Run with default settings:

```bash
python main.py
```

This will:
- Monitor `/dev/video0` at 10 FPS
- Use 640x480 resolution
- Record 60-second clips when cats are detected (confidence > 0.5)
- Save recordings to `recordings/` directory

### Command Line Options

```bash
python main.py [OPTIONS]
```

**Options:**

- `--config-file PATH`: Path to YAML configuration file (default: `config.yaml`)
- `--camera-device INDEX`: Camera index for libcamera (e.g., "0" for first camera, overrides config file)
- `--fps N`: Target frames per second (overrides config file)
- `--resolution WIDTHxHEIGHT`: Video resolution (overrides config file)
- `--threshold FLOAT`: Detection confidence threshold 0.0-1.0 (overrides config file)
- `--record-seconds N`: Recording duration in seconds (overrides config file)
- `--output-dir PATH`: Output directory for recordings (overrides config file)
- `--show-preview`: Enable preview window with bounding boxes
- `--test-record`: Record 10 seconds of camera footage for testing (bypasses cat detection)
- `--log-level LEVEL`: Set logging level - DEBUG, INFO, WARNING, ERROR, CRITICAL (default: `INFO`)

**Note:** All CLI arguments override values from the YAML configuration file.

### Examples

**Higher resolution and FPS:**

```bash
python main.py --resolution 1280x720 --fps 15
```

**Lower detection threshold (more sensitive):**

```bash
python main.py --threshold 0.3
```

**Custom output directory:**

```bash
# Absolute path
python main.py --output-dir /home/pi/cat_videos

# Or set in config.yaml:
# recording:
#   output_dir: "/home/pi/cat_videos"
# Then run: python main.py
```

**With preview window:**

```bash
python main.py --show-preview
```

**Custom camera index:**

```bash
python main.py --camera-device 1
```

**Debug logging:**

```bash
python main.py --log-level DEBUG
```

**Using custom config file:**

```bash
python main.py --config-file /path/to/my_config.yaml
```

**Combining config file and CLI overrides:**

```bash
# Use config.yaml but override threshold and output directory
python main.py --threshold 0.7 --output-dir /home/pi/cat_videos
```

**Test recording (10 seconds):**

```bash
# Record 10 seconds to test camera and recording setup
python main.py --test-record

# With preview window
python main.py --test-record --show-preview
```

## Recording Behavior

When a cat is detected:

1. **Recording starts immediately** upon first detection (confidence > threshold)
2. **Records for exactly 60 seconds** from the first detection timestamp
3. **Additional detections** during recording do not restart or extend the recording
4. **Filename format**: `cat_YYYYMMDD_HHMMSS.mp4` (e.g., `cat_20240115_143022.mp4`)
5. **Recordings saved** to the specified output directory (default: `recordings/`)

The system prevents multiple simultaneous recordings. If a cat is detected while already recording, the current recording continues until its 60-second duration completes.

## Detection Model

The system uses **YOLOv8n (nano)** from Ultralytics, optimized for CPU inference on Raspberry Pi:

- **Model**: YOLOv8n (pre-trained on COCO dataset)
- **Device**: CPU (no GPU required)
- **Input size**: 640x640 pixels (configurable in `config.py`)
- **Class**: Filters detections to only "cat" class (COCO class ID 15)

### Performance Tuning

To adjust detection performance vs. accuracy:

1. **Lower input size** (faster, less accurate):
   - Edit `config.py`: Change `DEFAULT_MODEL_SIZE` from `640` to `416` or `320`

2. **Reduce detection frequency**:
   - Lower `--fps` (e.g., `--fps 5`) to process fewer frames per second

3. **Adjust detection threshold**:
   - Lower threshold (`--threshold 0.3`) = more detections, more false positives
   - Higher threshold (`--threshold 0.7`) = fewer detections, fewer false positives

## Project Structure

```
cat-viewer/
├── main.py           # Entry point and monitoring loop
├── camera.py         # Camera interface (OpenCV wrapper)
├── detector.py       # Object detection (YOLOv8 wrapper)
├── recorder.py       # Video recording management
├── config.py         # Configuration defaults
├── requirements.txt  # Python dependencies
└── README.md        # This file
```

## IR Camera Setup

### Raspberry Pi Camera Module 2 NoIR

The **Raspberry Pi Camera Module 2 NoIR** works automatically with picamera2 - no special code changes are required. The NoIR camera lacks an infrared filter, allowing it to capture both visible and infrared light.

**Important Notes:**

1. **IR Illumination Required**: For actual infrared vision in low-light conditions, you need an IR light source (IR LEDs or IR illuminator). Without IR illumination, the camera will still work but won't provide enhanced night vision.

2. **Hardware Setup**:
   - Connect the camera module to the Raspberry Pi's CSI port
   - Ensure the camera interface is enabled in `raspi-config`:
     ```bash
     sudo raspi-config
     # Navigate to: Interface Options > Camera > Enable
     ```
   - Reboot after enabling the camera interface

3. **Software Configuration**: No special software configuration is needed - picamera2 automatically detects and works with NoIR cameras.

4. **Optional Camera Controls**: For better IR/low-light imaging, you can configure camera controls in `config.yaml` (see Configuration section):
   - `ExposureTime`: Control exposure (useful for IR/low-light)
   - `AnalogueGain`: Control gain (useful for low-light IR imaging)
   - `AeEnable`: Auto-exposure enable/disable

### Other IR Cameras

- **Raspberry Pi Camera Module with IR filter removed**: Works the same as NoIR module
- **USB IR cameras**: Must be supported by libcamera (check with `libcamera-hello --list-cameras`)

## Camera Setup Verification

Before running the application, verify your camera is properly set up:

### 1. Check Camera is Detected by libcamera

```bash
libcamera-hello --list-cameras
```

You should see your camera listed with an index (e.g., `0`). If nothing appears, the camera may not be detected or libcamera drivers may not be installed.

### 2. Test Camera with libcamera

```bash
libcamera-hello -t 0
```

This should display a camera preview for 5 seconds. If this works, libcamera is functioning correctly.

### 3. Verify picamera2 is Installed

```bash
python3 -c "from picamera2 import Picamera2; print('picamera2 is installed')"
```

If picamera2 is not installed:

```bash
sudo apt update
sudo apt install python3-picamera2
```

**Note:** If you need to install via pip instead of apt, you must first install system dependencies:

```bash
sudo apt install libcap-dev
pip install picamera2
```

However, it's strongly recommended to use the system package (`apt install python3-picamera2`) as it handles all dependencies correctly.

### 4. Test Camera with Test Recording

The easiest way to verify camera setup is to use the test recording mode:

```bash
python main.py --test-record --show-preview
```

This will:
- Attempt to open the camera via picamera2
- Validate it can read frames
- Record 10 seconds of video
- Show a preview window

If this succeeds, your camera is properly configured.

### 5. Verify Camera is Not in Use

If another process is using the camera, you'll get errors. Check for processes using libcamera:

```bash
ps aux | grep libcamera
```

Or try closing other applications that might use the camera.

### 6. Common Issues

**Issue: "Failed to open camera"**
- Camera not detected: Run `libcamera-hello --list-cameras` to see available cameras
- Wrong camera index: Try `--camera-device 1` or `--camera-device 2`
- picamera2 not installed: Install with `sudo apt install python3-picamera2`
- picamera2 not working: Test with `python3 -c 'from picamera2 import Picamera2; Picamera2()'`

**Issue: "Camera validation failed"**
- Camera opens but can't read frames
- Check camera is properly connected
- Verify camera hardware works: `libcamera-hello -t 0`
- Try different camera index
- Verify picamera2 can access camera: `python3 -c 'from picamera2 import Picamera2; p=Picamera2(); p.start(); print(p.capture_array().shape); p.stop()'`

**Issue: Continuous frame read failures**
- Camera disconnects during operation
- Check USB connection stability (for USB cameras)
- Verify camera power supply
- Try a different camera index
- Check if another process is using the camera

## Troubleshooting

### Camera Not Found

```
Error: Failed to open camera at 0
```

**Solutions:**
- Verify camera is detected: `libcamera-hello --list-cameras`
- Test camera: `libcamera-hello -t 0`
- Try different camera index: `--camera-device 1`
- Check picamera2 is installed: `python3 -c 'from picamera2 import Picamera2'`
- Install picamera2 if missing: `sudo apt install python3-picamera2`
- Verify libcamera drivers: `dpkg -l | grep libcamera`

### Low Performance / High CPU Usage

**Solutions:**
- Reduce FPS: `--fps 5`
- Lower resolution: `--resolution 320x240`
- Reduce model input size: Edit `config.py`, set `DEFAULT_MODEL_SIZE = 416`
- Process every Nth frame (requires code modification)

### Detection Not Working

**Solutions:**
- Lower threshold: `--threshold 0.3`
- Check camera feed: Use `--show-preview` to verify frames are being captured
- Verify lighting conditions (IR camera may need adequate IR illumination)
- Ensure model downloaded correctly (check internet connection on first run)

### Recording Fails

**Solutions:**
- Check disk space: `df -h`
- Verify output directory permissions: `mkdir -p recordings && chmod 755 recordings`
- For absolute paths in config.yaml, ensure the directory exists or has write permissions:
  ```bash
  mkdir -p /home/pi/cat_videos && chmod 755 /home/pi/cat_videos
  ```
- Try different codec (requires modifying `recorder.py`)

## License

This project is provided as-is for personal use.

## Notes

- The system runs continuously until stopped (Ctrl+C)
- Recordings are saved as MP4 files using the `mp4v` codec
- The YOLOv8n model is downloaded automatically on first use (~6MB)
- For best results, ensure adequate IR illumination for the camera
