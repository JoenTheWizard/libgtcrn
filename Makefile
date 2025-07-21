ONNXLIB=../onnxruntime/build/Linux/RelWithDebInfo/
ONNXINC=../onnxruntime/include/onnxruntime/core/session/

GTCRNINC=gtcrn/
GSTINC=gst/
UTILINC=util/

LD=-lonnxruntime -lfftw3f -lm

BUILDDIR=build
MODELDIR=models
MODELFILE=$(MODELDIR)/gtcrn_simple.onnx

default: build-offline-example libgtcrn.so libgstgtcrn.so

# build gtcrn offline example
build-offline-example: $(BUILDDIR)
	$(CC) example/gtcrn_offline_example.c gtcrn/gtcrn.c -L$(ONNXLIB) -I$(ONNXINC) -I$(GTCRNINC) -I$(UTILINC) $(LD) -lsndfile -o $(BUILDDIR)/gtcrn_offline_example

# build gtcrn library
libgtcrn.so: $(BUILDDIR)
	$(CC) -fPIC -shared gtcrn/gtcrn.c -I$(ONNXINC) -I$(GTCRNINC) -L$(ONNXLIB) $(LD) -o $(BUILDDIR)/libgtcrn.so

# build gtcrn gstreamer plugin
libgstgtcrn.so: $(BUILDDIR)
	$(CC) -Wall -fPIC -shared gtcrn/gtcrn.c gst/gstgtcrn.c -I$(GSTINC) -I$(GTCRNINC) -I$(ONNXINC) -L$(ONNXLIB) $$(pkg-config --cflags --libs gstreamer-1.0 gstreamer-audio-1.0) $(LD) -o $(BUILDDIR)/libgstgtcrn.so

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# pull a sample gtcrn model from official repo
pull-model: $(MODELFILE)
	@echo "Model downloaded to $(MODELFILE)"

$(MODELDIR):
	mkdir -p $(MODELDIR)

$(MODELFILE): | $(MODELDIR)
	wget -nc -O $(MODELFILE) https://github.com/Xiaobin-Rong/gtcrn/raw/refs/heads/main/stream/onnx_models/gtcrn_simple.onnx

clean:
	rm -rf $(BUILDDIR)
