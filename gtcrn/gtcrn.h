#ifndef GTCRN_H_
#define GTCRN_H_

#include <stdio.h>

#include <onnxruntime_c_api.h>
#include <fftw3.h>

/* Model input shape for gtcrn_simple.onnx uses 512 (n_fft / 2 + 1) */
#define MIX_SHAPE (1 * 257 * 1 * 2)

/* These are the default internal cache shapes for gtcrn_simple.onnx */
#define CONV_CACHE_SHAPE  (2 * 1 * 16 * 16 * 33)
#define TRA_CACHE_SHAPE   (2 * 3 * 1 * 1 * 16)
#define INTER_CACHE_SHAPE (2 * 1 * 33 * 16)

/* Save processing time from setting cache values if disabled.
 * WARNING: Disabling this will affect quality */
#define ENABLE_CACHE

/* Main methods for STFT, GTCRN inference and ISTFT
 * NOTE: The pre-trained GTCRN model expects the audio to be in 16 kHz format
 *
 * GTCRN models and source from:
 * https://github.com/Xiaobin-Rong/gtcrn
 *
 * To grab a base model, you can grab one from the official GTCRN repo or run:
 * wget https://github.com/Xiaobin-Rong/gtcrn/raw/refs/heads/main/stream/onnx_models/gtcrn_simple.onnx
 *
 * TODO:
 * - Make a config manager to configure GTCRN
 * - Support attenuation limit (not sure if possible with this model, might use interpolation)
 * - Use .ort format instead of .onnx to support minimal builds of onnxruntime
*/

#ifdef __cplusplus
extern "C" {
#endif

/* Make sure to avoid struct padding! */
typedef struct {
  OrtEnv            *env;
  OrtSession        *session;
  OrtSessionOptions *session_options;

  float *conv_cache;
  float *tra_cache;
  float *inter_cache;

  float* window;

  /* require r2c and c2r for STFT calculations */
  fftwf_plan fft_plan, ifft_plan;
  float *fft_input, *ifft_output;
  fftwf_complex *fft_output, *ifft_input;

  float *input_buffer, *output_buffer;
  int samples_in_buffer, samples_output;

} GTCRN;

GTCRN* gtcrn_init(const char *model_path);

size_t gtcrn_process(GTCRN *gtcrn, const float *input_audio, size_t input_len, float *output_audio);

void gtcrn_process_streaming(GTCRN *gtcrn, const float *input_chunk, size_t chunk_size, float *output_chunk, size_t *output_size);

void gtcrn_reset_streaming_state(GTCRN *gtcrn);

void gtcrn_print_model_metadata(GTCRN *gtcrn);

void gtcrn_free(GTCRN *gtcrn);

#ifdef __cplusplus
}
#endif

#endif /* GTCRN_H_ */
