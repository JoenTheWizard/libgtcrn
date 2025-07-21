#ifndef AUDIO_FILE_UTIL_H_
#define AUDIO_FILE_UTIL_H_

#include <sndfile.h>
#include <stdlib.h>
#include <string.h>

#define PCM_MODE SF_FORMAT_FLOAT //SF_FORMAT_PCM_32 //SF_FORMAT_FLOAT_16

/*
 * Writes audio_data (num_frames samples) to a mono 16kHz float WAV file.
 * Returns 0 on success, negative on error.
 */
static int write_audio_file(const char* file_name, const float* audio_data, sf_count_t num_frames, int sample_rate);

/*
 * Reads audio file into *out_audio_data (mono, allocated, must free).
 * Sets *out_sample_rate. Returns number of frames, or negative on error.
 * Refuses sample rates other than 16kHz.
 * Multi-channel sources are averaged to mono.
 */
static sf_count_t read_audio_file(const char* file_name, float** out_audio_data, int* out_sample_rate);

#ifdef AUDIO_FILE_UTIL_IMPLEMENTATION

static int write_audio_file(const char* file_name, const float* audio_data, sf_count_t num_frames, int sample_rate) {
    SF_INFO sf_info;
    memset(&sf_info, 0, sizeof(sf_info));
    sf_info.samplerate = sample_rate;
    sf_info.channels   = 1;
    sf_info.format     = SF_FORMAT_WAV | PCM_MODE;

    SNDFILE* file = sf_open(file_name, SFM_WRITE, &sf_info);
    if (!file)
        return -1;
    sf_writef_float(file, audio_data, num_frames);
    sf_close(file);
    return 0;
}

static sf_count_t read_audio_file(const char* file_name, float** out_audio_data, int* out_sample_rate) {
    SF_INFO sf_info;
    SNDFILE* file = sf_open(file_name, SFM_READ, &sf_info);
    if (!file)
        return -1;

    *out_sample_rate = sf_info.samplerate;
    if (sf_info.samplerate != 16000) {
        sf_close(file);
        return -2;
    }

    sf_count_t total_samples = sf_info.frames * sf_info.channels;
    float* audio_data = (float*)malloc(sizeof(float) * total_samples);
    if (!audio_data) {
        sf_close(file);
        return -3;
    }
    sf_readf_float(file, audio_data, sf_info.frames);
    sf_close(file);

    if (sf_info.channels == 1) {
        *out_audio_data = audio_data;
        return sf_info.frames;
    }

    float* mono_data = (float*)malloc(sizeof(float) * sf_info.frames);
    if (!mono_data) {
        free(audio_data);
        return -4;
    }
    for (sf_count_t i = 0; i < sf_info.frames; ++i) {
        float sum = 0.0f;
        for (int ch = 0; ch < sf_info.channels; ++ch) {
            sum += audio_data[i * sf_info.channels + ch];
        }
        mono_data[i] = sum / sf_info.channels;
    }

    free(audio_data);
    *out_audio_data = mono_data;

    return sf_info.frames;
}

#endif /* AUDIO_FILE_UTIL_IMPLEMENTATION */

#endif /* AUDIO_FILE_UTIL_H_ */
