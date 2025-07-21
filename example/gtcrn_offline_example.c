#include "gtcrn.h"

#define AUDIO_FILE_UTIL_IMPLEMENTATION
#include "audio_file_util.h"

#define DEBUG

int main(int argc, char *argv[]) {

    float *audio = NULL;
    int sample_rate = 0;
    sf_count_t frames = read_audio_file("audio/mix.wav", &audio, &sample_rate);
    if (frames <= 0) {
        fprintf(stderr, "Error with opening input audio file\n");
        return -1;
    }

    GTCRN *gtcrn = gtcrn_init((argc <= 1) ? "models/gtcrn_simple.onnx" : argv[1]);

    if (!gtcrn)
        return -1;

#ifdef DEBUG
    gtcrn_print_model_metadata(gtcrn);
#endif

    float *output_audio = calloc(frames, sizeof(float));
    size_t processed = gtcrn_process(gtcrn, audio, frames, output_audio);

    if (write_audio_file("enh.wav", output_audio, frames, sample_rate) != 0) {
        fprintf(stderr, "Error with writing audio file\n");
        free(audio);
        return -1;
    }

    free(audio);
    free(output_audio);
    gtcrn_free(gtcrn);
    return 0;
}