#ifndef __GST_GTCRN_H__
#define __GST_GTCRN_H__

#include <gst/gst.h>
#include <gst/base/gstbasetransform.h>
#include <gst/audio/audio.h>
#include <gst/audio/gstaudiofilter.h>

#include "gtcrn.h"

//typedef struct _GTCRN GTCRN;

G_BEGIN_DECLS

#define GST_TYPE_GTCRN (gst_gtcrn_get_type())
#define GST_GTCRN(obj) (G_TYPE_CHECK_INSTANCE_CAST((obj), GST_TYPE_GTCRN, GstGtcrn))
#define GST_GTCRN_CLASS(klass) (G_TYPE_CHECK_CLASS_CAST((klass), GST_TYPE_GTCRN, GstGtcrnClass))
#define GST_IS_GTCRN(obj) (G_TYPE_CHECK_INSTANCE_TYPE((obj), GST_TYPE_GTCRN))
#define GST_IS_GTCRN_CLASS(klass) (G_TYPE_CHECK_CLASS_TYPE((klass), GST_TYPE_GTCRN))

typedef struct _GstGtcrn GstGtcrn;
typedef struct _GstGtcrnClass GstGtcrnClass;

struct _GstGtcrn {
    GstAudioFilter parent;

    /* Properties */
    gchar *model_path;

    /* GTCRN processor */
    GTCRN *gtcrn;

    /* Audio format info */
    GstAudioInfo audio_info;

    /* Buffer for output samples */
    gfloat *pending_output;
    gsize pending_size;       /* Current number of samples in buffer */
    gsize pending_capacity;   /* Total capacity of buffer */

    /* Processing parameters */
    gint chunk_size;
    gint overlap_size;
    guint samples_processed;  /* Unused: track position for overlap-add */
    gboolean initialized;
};

struct _GstGtcrnClass {
    GstAudioFilterClass parent_class;
};

GType gst_gtcrn_get_type(void);

gboolean gst_gtcrn_plugin_init(GstPlugin *plugin);

G_END_DECLS

#endif /* __GST_GTCRN_H__ */