#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "gstgtcrn.h"

GST_DEBUG_CATEGORY_STATIC(gst_gtcrn_debug);
#define GST_CAT_DEFAULT gst_gtcrn_debug

enum {
    PROP_0,
    PROP_MODEL_PATH,
    PROP_LAST
};

#define DEFAULT_MODEL_PATH NULL

/* Pad templates - GTCRN expects 16kHz mono audio */
static GstStaticPadTemplate sink_template = GST_STATIC_PAD_TEMPLATE(
    "sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS("audio/x-raw, "
                   "format = (string) F32LE, "
                   "channels = (int) 1, "
                   "rate = (int) 16000, "
                   "layout = (string) interleaved")
);

static GstStaticPadTemplate src_template = GST_STATIC_PAD_TEMPLATE(
    "src",
    GST_PAD_SRC,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS("audio/x-raw, "
                   "format = (string) F32LE, "
                   "channels = (int) 1, "
                   "rate = (int) 16000, "
                   "layout = (string) interleaved")
);

static void gst_gtcrn_class_init(GstGtcrnClass *klass);
static void gst_gtcrn_init(GstGtcrn *gtcrn);
static void gst_gtcrn_finalize(GObject *object);

static void gst_gtcrn_set_property(GObject *object, guint prop_id, const GValue *value, GParamSpec *pspec);
static void gst_gtcrn_get_property(GObject *object, guint prop_id, GValue *value, GParamSpec *pspec);

static gboolean gst_gtcrn_setup(GstAudioFilter *filter, const GstAudioInfo *info);
static GstFlowReturn gst_gtcrn_transform_ip(GstBaseTransform *trans, GstBuffer *buf);
static gboolean gst_gtcrn_start(GstBaseTransform *trans);
static gboolean gst_gtcrn_stop(GstBaseTransform *trans);

/* GType class registration */
#define gst_gtcrn_parent_class parent_class
G_DEFINE_TYPE(GstGtcrn, gst_gtcrn, GST_TYPE_AUDIO_FILTER);

static void gst_gtcrn_class_init(GstGtcrnClass *klass) {
    GObjectClass *gobject_class = G_OBJECT_CLASS(klass);
    GstElementClass *element_class = GST_ELEMENT_CLASS(klass);
    GstBaseTransformClass *transform_class = GST_BASE_TRANSFORM_CLASS(klass);
    GstAudioFilterClass *filter_class = GST_AUDIO_FILTER_CLASS(klass);

    GST_DEBUG_CATEGORY_INIT(gst_gtcrn_debug, "gtcrn", 0, "GTCRN audio denoiser");

    gst_element_class_set_static_metadata(element_class,
        "GTCRN Audio Denoiser",
        "Filter/Effect/Audio",
        "Removes noise from audio using GTCRN neural network",
        "Jacques Software <software@jacques.com.au>");

    gst_element_class_add_static_pad_template(element_class, &sink_template);
    gst_element_class_add_static_pad_template(element_class, &src_template);

    gobject_class->set_property = gst_gtcrn_set_property;
    gobject_class->get_property = gst_gtcrn_get_property;
    gobject_class->finalize = gst_gtcrn_finalize;

    g_object_class_install_property(gobject_class, PROP_MODEL_PATH,
        g_param_spec_string("model-path", "Model Path",
                           "Path to the GTCRN ONNX model file",
                           DEFAULT_MODEL_PATH,
                           G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

    /* in-place methods */
    transform_class->transform_ip = GST_DEBUG_FUNCPTR(gst_gtcrn_transform_ip);
    transform_class->start = GST_DEBUG_FUNCPTR(gst_gtcrn_start);
    transform_class->stop = GST_DEBUG_FUNCPTR(gst_gtcrn_stop);

    filter_class->setup = GST_DEBUG_FUNCPTR(gst_gtcrn_setup);

    transform_class->passthrough_on_same_caps = FALSE;
    transform_class->transform_ip_on_passthrough = FALSE;
}

static void gst_gtcrn_init(GstGtcrn *gtcrn) {
    gtcrn->model_path = g_strdup(DEFAULT_MODEL_PATH);
    gtcrn->gtcrn = NULL;
    gtcrn->pending_output = NULL;
    gtcrn->pending_capacity = 0;
    gtcrn->pending_size = 0;
    gtcrn->chunk_size = 512;    /* GTCRN window size */
    gtcrn->overlap_size = 256;  /* GTCRN hop size */
    gtcrn->initialized = FALSE;
}

static void gst_gtcrn_finalize(GObject *object) {
    GstGtcrn *gtcrn = GST_GTCRN(object);

    g_free(gtcrn->model_path);

    if (gtcrn->gtcrn) {
        gtcrn_free(gtcrn->gtcrn);
        gtcrn->gtcrn = NULL;
    }

    if (gtcrn->pending_output) {
        g_free(gtcrn->pending_output);
        gtcrn->pending_output = NULL;
    }

    G_OBJECT_CLASS(parent_class)->finalize(object);
}

static void gst_gtcrn_set_property(GObject *object, guint prop_id, const GValue *value, GParamSpec *pspec) {
    GstGtcrn *gtcrn = GST_GTCRN(object);

    switch (prop_id) {
        case PROP_MODEL_PATH:
            g_free(gtcrn->model_path);
            gtcrn->model_path = g_value_dup_string(value);
            break;
        default:
            G_OBJECT_WARN_INVALID_PROPERTY_ID(object, prop_id, pspec);
            break;
    }
}

static void gst_gtcrn_get_property(GObject *object, guint prop_id, GValue *value, GParamSpec *pspec) {
    GstGtcrn *gtcrn = GST_GTCRN(object);

    switch (prop_id) {
        case PROP_MODEL_PATH:
            g_value_set_string(value, gtcrn->model_path);
            break;
        default:
            G_OBJECT_WARN_INVALID_PROPERTY_ID(object, prop_id, pspec);
            break;
    }
}

static gboolean gst_gtcrn_setup(GstAudioFilter *filter, const GstAudioInfo *info) {
    GstGtcrn *gtcrn = GST_GTCRN(filter);

    /* Validate audio format. Refer to GTCRN docs for more info. */
    if (GST_AUDIO_INFO_FORMAT(info) != GST_AUDIO_FORMAT_F32LE) {
        GST_ERROR_OBJECT(gtcrn, "Unsupported audio format, expected F32LE");
        return FALSE;
    }

    if (GST_AUDIO_INFO_CHANNELS(info) != 1) {
        GST_ERROR_OBJECT(gtcrn, "Unsupported channel count, expected 1 (mono)");
        return FALSE;
    }

    if (GST_AUDIO_INFO_RATE(info) != 16000) {
        GST_ERROR_OBJECT(gtcrn, "Unsupported sample rate, expected 16000 Hz");
        return FALSE;
    }

    gtcrn->audio_info = *info;
    return TRUE;
}

/* ensure pending output buffer has enough capacity */
static void ensure_pending_capacity(GstGtcrn *gtcrn, gsize required_size) {
    if (gtcrn->pending_capacity < required_size) {
        gsize new_capacity = MAX(gtcrn->pending_capacity * 2, required_size);
        gtcrn->pending_output = g_realloc(gtcrn->pending_output, new_capacity * sizeof(gfloat));
        gtcrn->pending_capacity = new_capacity;
    }
}

/* append data to pending output buffer */
static void append_to_pending_output(GstGtcrn *gtcrn, const gfloat *data, gsize size) {
    ensure_pending_capacity(gtcrn, gtcrn->pending_size + size);
    memcpy(gtcrn->pending_output + gtcrn->pending_size, data, size * sizeof(gfloat));
    gtcrn->pending_size += size;
}

/* consume data from pending output buffer */
static gsize consume_from_pending_output(GstGtcrn *gtcrn, gfloat *dest, gsize max_size) {
    gsize samples_to_copy = MIN(max_size, gtcrn->pending_size);
    
    if (samples_to_copy > 0) {
        memcpy(dest, gtcrn->pending_output, samples_to_copy * sizeof(gfloat));
        
        /* Move remaining data to front of buffer */
        if (gtcrn->pending_size > samples_to_copy) {
            memmove(gtcrn->pending_output, 
                   gtcrn->pending_output + samples_to_copy,
                   (gtcrn->pending_size - samples_to_copy) * sizeof(gfloat));
        }
        
        gtcrn->pending_size -= samples_to_copy;
    }
    
    return samples_to_copy;
}

static gboolean gst_gtcrn_start(GstBaseTransform *trans) {
    GstGtcrn *gtcrn = GST_GTCRN(trans);

    if (!gtcrn->model_path) {
        GST_ERROR_OBJECT(gtcrn, "Model path not set");
        return FALSE;
    }

    gtcrn->gtcrn = gtcrn_init(gtcrn->model_path);
    if (!gtcrn->gtcrn) {
        GST_ERROR_OBJECT(gtcrn, "Failed to initialize GTCRN with model: %s", gtcrn->model_path);
        return FALSE;
    }

    gtcrn_reset_streaming_state(gtcrn->gtcrn);
    
    /* Initialize pending output buffer */
    gtcrn->pending_size = 0;
    gtcrn->pending_capacity = 4096;  /* initial capacity */
    gtcrn->pending_output = g_malloc(gtcrn->pending_capacity * sizeof(gfloat));
    
    gtcrn->initialized = TRUE;
    GST_INFO_OBJECT(gtcrn, "GTCRN initialized successfully with model: %s", gtcrn->model_path);

    return TRUE;
}

static gboolean gst_gtcrn_stop(GstBaseTransform *trans) {
    GstGtcrn *gtcrn = GST_GTCRN(trans);

    if (gtcrn->gtcrn) {
        gtcrn_free(gtcrn->gtcrn);
        gtcrn->gtcrn = NULL;
    }

    if (gtcrn->pending_output) {
        g_free(gtcrn->pending_output);
        gtcrn->pending_output = NULL;
    }
    
    gtcrn->pending_size = 0;
    gtcrn->pending_capacity = 0;
    gtcrn->initialized = FALSE;
    return TRUE;
}

/* TODO: Fix the clicking/popping sounds. Could have something to do with the
 * frame buffering, overlap or fade-in/out effects.
 * https://dsp.stackexchange.com/questions/81333/inverse-stft-causing-unwanted-noise-spikes */
static GstFlowReturn gst_gtcrn_transform_ip(GstBaseTransform *trans, GstBuffer *buf) {
    GstGtcrn *gtcrn = GST_GTCRN(trans);

    if (!gtcrn->initialized || !gtcrn->gtcrn) {
        GST_ERROR_OBJECT(gtcrn, "GTCRN not initialized");
        return GST_FLOW_ERROR;
    }

    GstMapInfo map;
    if (!gst_buffer_map(buf, &map, GST_MAP_READWRITE)) {
        GST_ERROR_OBJECT(gtcrn, "Failed to map buffer");
        return GST_FLOW_ERROR;
    }

    gsize n_samples = map.size / sizeof(gfloat);
    gfloat *audio_data = (gfloat *)map.data;

    /* process input and get available output */
    /* allocate extra space for potential output but gstreamer should assure output buffer size must <= input buffer size! */
    gfloat *output_chunk = g_malloc(n_samples * 2 * sizeof(gfloat));
    size_t output_size = 0;
    
    gtcrn_process_streaming(gtcrn->gtcrn, audio_data, n_samples, output_chunk, &output_size);
    
    if (output_size > 0) {
        /* new output to pending buffer */
        append_to_pending_output(gtcrn, output_chunk, output_size);
    }
    
    g_free(output_chunk);

    /* fill current buffer with available output */
    gsize samples_copied = consume_from_pending_output(gtcrn, audio_data, n_samples);

    /* zero-pad if needed */
    if (samples_copied < n_samples) {
        memset(audio_data + samples_copied, 0, (n_samples - samples_copied) * sizeof(gfloat));
    }

    GST_DEBUG_OBJECT(gtcrn, "Processed %zu samples, output %zu samples, pending %zu",
                    n_samples, samples_copied, gtcrn->pending_size);

    gst_buffer_unmap(buf, &map);
    return GST_FLOW_OK;
}

/* entry point to initialize the plug-in
 * initialize the plug-in itself
 * register the element factories and other features
 */
gboolean gst_gtcrn_plugin_init(GstPlugin *plugin) {
    return gst_element_register(plugin, "gtcrn", GST_RANK_NONE, GST_TYPE_GTCRN);
}

#ifndef PACKAGE
#define PACKAGE "gtcrn"
#endif

#define VERSION "1.0.0"

GST_PLUGIN_DEFINE(
    GST_VERSION_MAJOR,
    GST_VERSION_MINOR,
    gtcrn,
    "GTCRN audio denoising plugin",
    gst_gtcrn_plugin_init,
    VERSION,
    "LGPL",
    PACKAGE,
    "http://www.jacques.com.au"
)
