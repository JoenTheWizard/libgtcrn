# GTCRN library

The GTCRN library in C used for audio denoising.

Includes: 
- Offline processing example
- GStreamer plugin

Credit to [Xiaobin-Rong's GTCRN model](https://github.com/Xiaobin-Rong/gtcrn)

## GTCRN Project structure

- `audio/` - WAV audio samples
- `example/` - Example GTCRN library usage
- `gst/` - GTCRN GStreamer implementation
- `gtcrn/` - GTCRN Library implementation
- `util/` - Utility libs/headers for other purposes

## Build steps

This project requires `onnxruntime` and `fftw3`. For `onnxruntime` you will need to either build it or you can simply download it from the [releases](https://github.com/microsoft/onnxruntime/releases/). For build instructions of `onnxruntime`, refer below.

### Build libonnxruntime.so

It's recommended to refer to [here](https://onnxruntime.ai/docs/build/inferencing.html) for further detailed steps and info.

1. Clone `ONNXRuntime` project (note that this was done outside of the `libgtcrn` repo project folder).

```sh
git clone --recursive https://github.com/Microsoft/onnxruntime.git
cd onnxruntime
```

2. Run the build script (note this produced a large shared object file of 760M for some reason. I think there is a way to reduce this by some certain build parameters.) 

```sh
./build.sh --config RelWithDebInfo --build_shared_lib --parallel --compile_no_warning_as_error --skip_submodule_sync
```

**NOTE**: If your linked library and included headers are from different ONNX Runtime versions, you'll get a warning. To fix this, check out the matching ONNX Runtime version in your repo, for example:
```sh
# For example if using ONNXRuntime v1.22
git checkout rel-1.22.0
```

### Build GTCRN

If prerequisites are met, you can simply just run `make` to produce

- `gtcrn_offline_example` - Executable binary with offline processing example
- `libgtcrn.so` - GTCRN library shared object binary 
- `libgstgtcrn.so` - GTCRN GStreamer plugin (copy this to your GStreamer folder, typically located `/usr/lib/x86_64-linux-gnu/gstreamer1.0/`)

You can also pull a sample model by doing `make pull-model`.

1. If you just want the `libgtcrn.so`, simply run `make libgtcrn.so`

2. If you just want the `libgstgtcrn.so`, simply run `make libgstgtcrn.so`.

**NOTE**: You can set the `ONNXLIB` parameter for ONNX lib and `ONNXINC` for ONNX header include (example `make ONNXLIB=/path/to/onnx-lib ONNXINC=/path/to/onnx-inc`)

## GTCRN GStreamer example usage

1. Input wav file with output wav file

```sh
gst-launch-1.0 filesrc location=audio/mix.wav ! decodebin ! audioconvert ! audioresample ! audio/x-raw,format=F32LE,channels=1,rate=16000 ! gtcrn model-path=models/gtcrn_simple.onnx ! wavenc ! filesink location=out.wav
```

2. Input wav played out of audio sink

```sh
gst-launch-1.0 filesrc location=audio/mix.wav ! decodebin ! audioconvert ! audioresample ! audio/x-raw,format=F32LE,channels=1,rate=16000 ! gtcrn model-path=models/gtcrn_simple.onnx ! audioconvert ! alsasink
```

## To-do

- Make a config manager to configure GTCRN
- Support attenuation limit (not sure if possible with this model, might just interpolate noisy and enhanced audio) and lookahead
- Use `.ort` format instead of `.onnx` to support minimal builds of onnxruntime (this will require converting pre-trained models)
- ~~Use `libgtcrn` to make `libgstgtcrn` (GStreamer) for real-time~~
- ~~Convert class to libgtcrn~~
